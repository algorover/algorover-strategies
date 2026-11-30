from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-rsi-vwap-supertrend-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _PineSuperTrend:
    """Pine ta.supertrend direction: -1 uptrend, 1 downtrend."""

    def __init__(self, multiplier: float) -> None:
        self._mult = multiplier
        self._upper: float | None = None
        self._lower: float | None = None
        self._prev_st: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float, atr: float) -> None:
        hl2 = (high + low) / 2.0
        basic_upper = hl2 + self._mult * atr
        basic_lower = hl2 - self._mult * atr
        prev_upper = self._upper
        prev_lower = self._lower
        if prev_upper is None or prev_lower is None:
            upper, lower = basic_upper, basic_lower
        else:
            upper = min(basic_upper, prev_upper) if close <= prev_upper else basic_upper
            lower = max(basic_lower, prev_lower) if close >= prev_lower else basic_lower
        if self._prev_st is None or prev_upper is None:
            direction = 1
        elif self._prev_st == prev_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self._upper = upper
        self._lower = lower
        self.direction = direction
        self._prev_st = lower if direction < 0 else upper


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaCrossRsiVwapSupertrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 50
    ema_long_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    supertrend_factor: PositiveFloat = 2.0
    supertrend_atr_length: PositiveInt = 10
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossRsiVwapSupertrendBracketFlip(Strategy):
    """EMA golden/death cross with RSI, session VWAP, and SuperTrend ATR brackets.

    FMZ index 4162 (Multi-Dimensional-Technical-Indicator-Composite-Trend-Tracking-Quantitative-Trading-Strategy.md).
    Long on EMA50 cross above EMA200 with RSI 40-65, close above VWAP, SuperTrend direction 1;
    short on crossunder with RSI 60-80, close below VWAP, direction -1. Brackets at 1.5 ATR stop
    and 2R take profit. Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.
    2026-08-18: SuperTrend uses Pine ``ta.supertrend`` convention (-1 up, 1 down) with literal
    ``== 1`` / ``== -1`` entry comparisons from source.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal (or a signal on a bar whose take profit
    just closed the position) closes reduce-only first and defers the entry until
    ``on_position_closed`` proves the account flat with no pending orders; brackets are
    recorded only when an entry is actually submitted. When a position has no recorded
    bracket (e.g. after a restart) the 1.5 ATR stop and 2R target are rebuilt from the
    actual average entry price and current ATR, or the position is closed through the exit
    latch when ATR is not ready. A stop hit cancels open orders and latches reduce-only
    closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket rebuild from the actual fill and exit latch.
    """

    def __init__(self, config: EmaCrossRsiVwapSupertrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._st_atr = _WilderAtr(int(config.supertrend_atr_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._supertrend = _PineSuperTrend(float(config.supertrend_factor))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._session_date: datetime | None = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        closing = False
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._advance(bar, trade=True)
                return
            is_long = is_short = in_position = False
        elif (is_long and high >= self._take_profit_price) or (
            is_short and low <= self._take_profit_price
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_brackets()
            is_long = is_short = False
            closing = True

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig, atr_val = signals
        close = bar.close.as_double()
        if long_sig and not is_long and atr_val is not None:
            side, opposite = OrderSide.BUY, is_short
        elif short_sig and not is_short and atr_val is not None:
            side, opposite = OrderSide.SELL, is_long
        else:
            return
        if opposite or closing:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close, atr_val)
            if opposite:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, atr_val)

    def _open(self, side: OrderSide, price: float, atr_val: float) -> None:
        if self._enter(side, price):
            self._set_brackets(price, atr_val, long=side == OrderSide.BUY)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr_val)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_brackets()
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded bracket (e.g. restart): rebuild from the actual fill, else exit.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0 or self._atr.value is None or float(self._atr.value) <= 0.0:
                return True
            self._set_brackets(entry, float(self._atr.value), long=is_long)
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        session_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        self._session_pv += close * volume
        self._session_volume += volume
        vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

        prev_short = self._prev_short
        prev_long = self._prev_long
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._st_atr.update(high, low, close)
        self._atr.update(high, low, close)
        if self._st_atr.value is not None:
            self._supertrend.update(high, low, close, float(self._st_atr.value))

        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._atr.value is not None
            and self._st_atr.value is not None
            and prev_short is not None
            and prev_long is not None
        ):
            if self._ema_short.initialized and self._ema_long.initialized:
                self._prev_short = float(self._ema_short.value)
                self._prev_long = float(self._ema_long.value)
            return None

        short_val = float(self._ema_short.value)
        long_val = float(self._ema_long.value)
        rsi_val = float(self._rsi.value)
        st_dir = self._supertrend.direction
        atr_val = float(self._atr.value)
        long_sig = (
            _crossed_over(prev_short, prev_long, short_val, long_val)
            and rsi_val > 40.0
            and rsi_val < 65.0
            and close > vwap
            and st_dir == 1
        )
        short_sig = (
            _crossed_under(prev_short, prev_long, short_val, long_val)
            and rsi_val > 60.0
            and rsi_val < 80.0
            and close < vwap
            and st_dir == -1
        )
        self._prev_short = short_val
        self._prev_long = long_val
        if not trade:
            return None
        return long_sig, short_sig, atr_val

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        dist = atr_val * 1.5
        tp_dist = dist * float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry - dist
            self._take_profit_price = entry + tp_dist
        else:
            self._stop_price = entry + dist
            self._take_profit_price = entry - tp_dist

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_short = None
        self._prev_long = None
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
