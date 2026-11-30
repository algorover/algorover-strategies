from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-rsi-macd-volume-atr-trail-flip"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self._prev_value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        self._prev_value = self.value
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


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


class SmaRsiMacdVolumeAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast_length: PositiveInt = 50
    sma_slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 40.0
    rsi_overbought: PositiveFloat = 60.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    volume_ma_length: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.0
    use_volume_filter: bool = True
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 4.0
    partial_atr_mult: PositiveFloat = 2.5
    trail_atr_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaRsiMacdVolumeAtrTrailFlip(Strategy):
    """SMA trend with RSI cross, MACD and volume filter plus ATR trail brackets.

    FMZ index 4283 (Multi-Indicator-Trend-Cross-with-ATR-Dynamic-Volatility-Strategy.md).
    Long on bullish SMA stack, RSI crossing above oversold, MACD above signal and
    volume filter; short mirrored. Partial take at 2.5x ATR, final stop 2x and
    take-profit 4x from entry with 1.5x ATR trailing offset. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. ATR stop/trail and take-profit exits close reduce-only through a persistent
    latch (cancel open orders, keep closing until flat with nothing pending); the partial take
    is a reduce-only half close. After a restart an open position without bracket state
    rebuilds its ATR levels from the actual average entry price and the current ATR; a net
    position without a strategy position record (or with no ATR yet) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch and restart bracket rebuild.
    """

    def __init__(self, config: SmaRsiMacdVolumeAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.sma_fast_length >= config.sma_slow_length:
            raise ValueError("sma_fast_length must be less than sma_slow_length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._partial_price = 0.0
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_offset = 0.0
        self._partial_done = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending
        if in_position and not exit_now:
            if self._stop_price <= 0.0 and not self._restore_brackets(long=is_long):
                # Position without bracket state, strategy record or ATR: exit rather than hold.
                exit_now = True
            elif is_long:
                exit_now = self._manage_long(high, low, trade_id)
            else:
                exit_now = self._manage_short(high, low, trade_id)

        signals = self._advance(bar, trade=True)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        atr_val = self._atr.value
        if atr_val is None:
            return
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, atr_val)
            else:
                self._open(OrderSide.BUY, close, atr_val)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, atr_val)
            else:
                self._open(OrderSide.SELL, close, atr_val)

    def _open(self, side: OrderSide, close: float, atr_val: float) -> None:
        if not self._enter(side, close):
            return
        if side == OrderSide.BUY:
            self._arm_long(close, atr_val)
        else:
            self._arm_short(close, atr_val)

    def _flip(self, side: OrderSide, close: float, atr_val: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close, atr_val)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._clear_position_state()
        self._open(side, close, atr_val)

    def _restore_brackets(self, *, long: bool) -> bool:
        """Rebuild ATR levels from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr_val = self._atr.value
        if not positions or atr_val is None or atr_val <= 0.0:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        if long:
            self._arm_long(entry, atr_val)
        else:
            self._arm_short(entry, atr_val)
        # The partial-take state is unknown after a restart; do not halve again.
        self._partial_done = True
        return True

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
        self._clear_position_state()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _arm_long(self, close: float, atr_val: float) -> None:
        self._entry_price = close
        self._stop_price = close - float(self.config.stop_atr_mult) * atr_val
        self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr_val
        self._partial_price = close + float(self.config.partial_atr_mult) * atr_val
        self._trail_peak = close
        self._trail_offset = float(self.config.trail_atr_mult) * atr_val
        self._partial_done = False

    def _arm_short(self, close: float, atr_val: float) -> None:
        self._entry_price = close
        self._stop_price = close + float(self.config.stop_atr_mult) * atr_val
        self._take_profit_price = close - float(self.config.take_profit_atr_mult) * atr_val
        self._partial_price = close - float(self.config.partial_atr_mult) * atr_val
        self._trail_floor = close
        self._trail_offset = float(self.config.trail_atr_mult) * atr_val
        self._partial_done = False

    def _manage_long(self, high: float, low: float, trade_id: InstrumentId) -> bool:
        """Return True when the stop/trail or take-profit is hit."""
        self._trail_peak = max(self._trail_peak, high)
        trail_stop = self._trail_peak - self._trail_offset
        stop = max(self._stop_price, trail_stop)
        if low <= stop or high >= self._take_profit_price:
            return True
        if not self._partial_done and high >= self._partial_price:
            self._partial_close(trade_id, OrderSide.SELL)
            self._partial_done = True
        return False

    def _manage_short(self, high: float, low: float, trade_id: InstrumentId) -> bool:
        """Return True when the stop/trail or take-profit is hit."""
        self._trail_floor = min(self._trail_floor, low)
        trail_stop = self._trail_floor + self._trail_offset
        stop = min(self._stop_price, trail_stop)
        if high >= stop or low <= self._take_profit_price:
            return True
        if not self._partial_done and low <= self._partial_price:
            self._partial_close(trade_id, OrderSide.BUY)
            self._partial_done = True
        return False

    def _partial_close(self, trade_id: InstrumentId, side: OrderSide) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        if not positions:
            return
        qty = positions[0].quantity.as_double() / 2.0
        if qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=trade_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._sma_fast.update_raw(close)
        self._sma_slow.update_raw(close)
        self._rsi.update(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._volume_ma.update_raw(volume)
        self._atr.update(high, low, close)
        if not (
            self._sma_fast.initialized
            and self._sma_slow.initialized
            and self._rsi.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._volume_ma.initialized
            and self._atr.value is not None
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        signal_line = float(self._macd_signal.value)
        rsi_val = self._rsi.value
        prev_rsi = self._rsi._prev_value
        bull_trend = float(self._sma_fast.value) > float(self._sma_slow.value)
        bear_trend = float(self._sma_fast.value) < float(self._sma_slow.value)
        volume_ok = (
            not self.config.use_volume_filter
            or volume > float(self._volume_ma.value) * float(self.config.volume_multiplier)
        )
        long_sig = (
            bull_trend
            and _crossed_over(prev_rsi, float(self.config.rsi_oversold), rsi_val, float(self.config.rsi_oversold))
            and macd_line > signal_line
            and volume_ok
        )
        short_sig = (
            bear_trend
            and _crossed_under(prev_rsi, float(self.config.rsi_overbought), rsi_val, float(self.config.rsi_overbought))
            and macd_line < signal_line
            and volume_ok
        )
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _clear_position_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._partial_price = 0.0
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_offset = 0.0
        self._partial_done = False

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
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._volume_ma.reset()
        self._clear_position_state()
        self._exit_pending = False
        self._deferred_entry = None
