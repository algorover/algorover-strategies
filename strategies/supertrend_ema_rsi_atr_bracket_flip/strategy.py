from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-ema-rsi-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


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


class _CustomSupertrend:
    """Pine custom SuperTrend with multiplier on high/low ATR bands (not ta.supertrend)."""

    def __init__(self, multiplier: float) -> None:
        self._mult = multiplier
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> int:
        up = high - self._mult * atr
        dn = low + self._mult * atr
        prev_close = self._prev_close
        prev_trend_up = self.trend_up
        prev_trend_down = self.trend_down
        if prev_trend_up is None or prev_trend_down is None:
            self.trend_up = up
            self.trend_down = dn
        else:
            assert prev_close is not None
            self.trend_up = min(up, prev_trend_up) if prev_close > prev_trend_up else up
            self.trend_down = max(dn, prev_trend_down) if prev_close < prev_trend_down else dn
        if prev_trend_up is not None:
            if close > prev_trend_up:
                self.trend = 1
            elif close < prev_trend_down:
                self.trend = -1
        self._prev_close = close
        return self.trend


class SupertrendEmaRsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 3
    slow_ema_length: PositiveInt = 6
    atr_length: PositiveInt = 3
    supertrend_multiplier: PositiveFloat = 1.0
    stop_loss_atr_mult: PositiveFloat = 2.5
    take_profit_atr_mult: PositiveFloat = 4.0
    rsi_length: PositiveInt = 10
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 30.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendEmaRsiAtrBracketFlip(Strategy):
    """EMA crossover with custom SuperTrend, RSI filter, and ATR brackets.

    FMZ index 4241 (Multi-Technical-Indicator-Trend-Following-Strategy-with-RSI-Momentum-Filter.md).
    Long on fast EMA cross above slow EMA with SuperTrend trend 1 and RSI below overbought;
    short on crossunder with trend -1 and RSI above oversold. ATR stop/take-profit refreshed
    each bar while in position, anchored to entry price like Pine ``position_avg_price``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Time filter input is always true in
    Pine and omitted. Review 2026-08-18: bracket refresh uses stored entry price, not bar close.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side (with its signal-bar entry
    reference and ATR) only in ``on_position_closed`` once flat with no pending orders.
    The source entry-anchored ATR stop is the loss exit; after a restart without bracket
    state it is rebuilt from the actual average entry and the latest ATR, a position
    without a strategy position record is closed, and every bracket exit latches
    reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: SupertrendEmaRsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be at least 0.1")
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._supertrend = _CustomSupertrend(float(config.supertrend_multiplier))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and self._entry_price <= 0.0:
            self._restore_brackets(is_long)
        bracket_hit = in_position and (
            self._entry_price <= 0.0
            or (is_long and (low <= self._stop_price or high >= self._take_profit_price))
            or (is_short and (high >= self._stop_price or low <= self._take_profit_price))
        )
        exiting = self._exit_pending or bracket_hit
        if bracket_hit:
            self._reset_brackets()
        latched = exiting and self._latch_exit(in_position)

        signals = self._advance(bar, trade=True)
        if latched:
            return
        if exiting:
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, atr_val = signals
        close = bar.close.as_double()
        side = None
        if long_entry and not is_long and atr_val is not None:
            side = OrderSide.BUY
        elif short_entry and not is_short and atr_val is not None:
            side = OrderSide.SELL
        if side is not None:
            if in_position:
                # Close reduce-only first; the new side opens only once actually flat.
                self._deferred_entry = (side, close, atr_val)
                self._reset_brackets()
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._open(side, close, atr_val)
        elif is_long and atr_val is not None and self._entry_price > 0.0:
            self._set_brackets(self._entry_price, atr_val, long=True)
        elif is_short and atr_val is not None and self._entry_price > 0.0:
            self._set_brackets(self._entry_price, atr_val, long=False)

    def _open(self, side: OrderSide, close: float, atr_val: float) -> None:
        """Enter at the signal close and anchor the ATR brackets to it like the source."""
        self._entry_price = close
        self._set_brackets(close, atr_val, long=side == OrderSide.BUY)
        if not self._enter(side, close):
            self._reset_brackets()

    def _restore_brackets(self, is_long: bool) -> None:
        """Restart without bracket state: anchor to the actual average entry and latest ATR."""
        entry = self._fill_price()
        atr_val = self._atr.value
        if entry is None or atr_val is None:
            return
        self._entry_price = entry
        self._set_brackets(entry, atr_val, long=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._rsi.update_raw(close)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            trend = self._supertrend.update(high, low, close, atr_val)
        else:
            trend = self._supertrend.trend
        if not (self._fast_ema.initialized and self._slow_ema.initialized and self._rsi.initialized):
            self._prev_fast = float(self._fast_ema.value) if self._fast_ema.initialized else None
            self._prev_slow = float(self._slow_ema.value) if self._slow_ema.initialized else None
            return None
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        rsi_val = float(self._rsi.value)
        long_entry = False
        short_entry = False
        if prev_fast is not None and prev_slow is not None:
            long_entry = (
                _crossed_over(prev_fast, prev_slow, fast, slow)
                and trend == 1
                and rsi_val < self.config.rsi_overbought
            )
            short_entry = (
                _crossed_under(prev_fast, prev_slow, fast, slow)
                and trend == -1
                and rsi_val > self.config.rsi_oversold
            )
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return None
        return long_entry, short_entry, atr_val

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        if long:
            self._stop_price = entry - self.config.stop_loss_atr_mult * atr_val
            self._take_profit_price = entry + self.config.take_profit_atr_mult * atr_val
        else:
            self._stop_price = entry + self.config.stop_loss_atr_mult * atr_val
            self._take_profit_price = entry - self.config.take_profit_atr_mult * atr_val

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr_val)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._rsi.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._supertrend = _CustomSupertrend(float(self.config.supertrend_multiplier))
        self._prev_fast = None
        self._prev_slow = None
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
