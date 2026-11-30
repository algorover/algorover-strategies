from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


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


STRATEGY_SLUG = "ema9-21-rsi-vwap-vol-atr-bracket-flip"


class Ema921RsiVwapVolAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 9
    ema_long_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 65.0
    rsi_oversold: PositiveFloat = 35.0
    rsi_long_floor: PositiveFloat = 40.0
    rsi_short_ceiling: PositiveFloat = 60.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    volume_avg_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.2
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema921RsiVwapVolAtrBracketFlip(Strategy):
    """EMA9/21 stance with RSI band, session VWAP, volume filter, and ATR pct brackets.

    FMZ index 5759 (高频动态多指标均线交叉策略-High-Frequency-Dynamic-Multi-Indicator-
    Moving-Average-Crossover-Strategy.md). Long when close above both EMAs, RSI 40-65,
    above VWAP, and volume spike; short when below both EMAs, RSI 35-60, below VWAP.
    Brackets at entry ± ``atr * multiplier / 100`` percent of price. Source intraday
    5-min design → ``5-MINUTE-LAST-EXTERNAL`` (backtest header ``1d`` is FMZ boilerplate).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip, or a same-bar re-entry after a bracket exit, closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The ATR
    percent brackets (``atr * atr_multiplier / 100`` percent of price) are usually far
    outside the market on 5-minute bars, so the added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches that percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending. A position without known brackets is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Ema921RsiVwapVolAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._vol_avg = SimpleMovingAverage(int(config.volume_avg_length))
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
        long_sig, short_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        bracket_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = bracket_hit = False
        if self._has_pending():
            return

        if bracket_hit:
            is_long = is_short = False
        atr_val = self._atr.value
        side = None
        if atr_val is not None:
            if long_sig and not is_long:
                side = OrderSide.BUY
            elif short_sig and not is_short:
                side = OrderSide.SELL
        if side is None:
            if bracket_hit:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            return
        if in_position:
            # Close the old position first; open only once actually flat.
            self._deferred_entry = (side, close, float(atr_val))
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        self._enter(side, close, float(atr_val))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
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

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)
        self._vol_avg.update_raw(volume)

        long_sig = short_sig = False
        if (
            trade
            and self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._vol_avg.initialized
            and self._atr.value is not None
        ):
            ema_s = float(self._ema_short.value)
            ema_l = float(self._ema_long.value)
            rsi_pct = float(self._rsi.value) * 100.0
            vol_ok = volume > float(self._vol_avg.value) * float(self.config.volume_multiplier)
            long_sig = (
                close > ema_s
                and close > ema_l
                and float(self.config.rsi_long_floor) < rsi_pct < float(self.config.rsi_overbought)
                and close > vwap
                and vol_ok
            )
            short_sig = (
                close < ema_s
                and close < ema_l
                and float(self.config.rsi_oversold) < rsi_pct < float(self.config.rsi_short_ceiling)
                and close < vwap
                and vol_ok
            )
        return long_sig, short_sig

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            # Position without known brackets (restart/external): exit rather than hold it.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        pct = atr_val * float(self.config.atr_multiplier) / 100.0
        if long:
            self._stop_price = entry * (1.0 - pct)
            self._take_profit_price = entry * (1.0 + pct)
        else:
            self._stop_price = entry * (1.0 + pct)
            self._take_profit_price = entry * (1.0 - pct)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr_val)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr_val: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(price, atr_val, long=side == OrderSide.BUY)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_brackets()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
