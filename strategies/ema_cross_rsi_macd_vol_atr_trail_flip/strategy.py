from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "ema-cross-rsi-macd-vol-atr-trail-flip"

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


class EmaCrossRsiMacdVolAtrTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 20
    ema_slow_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.5
    trailing_stop_mult: PositiveFloat = 3.5
    use_volume_filter: bool = True
    volume_sma_length: PositiveInt = 20
    volume_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossRsiMacdVolAtrTrailFlip(Strategy):
    """EMA cross with RSI, MACD histogram, volume filter, and ATR stop at entry.

    FMZ index 4285 (Multi-Indicator-Trend-Momentum-Trading-Strategy-with-Dynamic-Risk-Management-System.md).
    Long on fast EMA crossing above slow EMA with RSI above oversold, positive MACD histogram,
    and optional volume surge; short on bearish cross with RSI below overbought and negative
    histogram. Fixed ATR trailing stop from entry bar close. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Pine percent-of-equity sizing replaced by managed
    ``order_fraction`` of ``initial_capital`` x ``leverage``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The ATR stop (``trailing_stop_mult`` x ATR from the signal
    close) is recorded only when an entry is submitted; an open position without a
    recorded stop (e.g. after a restart) has it rebuilt from the actual average entry
    price with the current ATR, or is closed when ATR is not ready or no strategy
    position record exists. A stop hit cancels open orders and latches reduce-only
    closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop rebuild from the actual fill and exit latch.
    """

    def __init__(self, config: EmaCrossRsiMacdVolAtrTrailFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.trailing_stop_mult < 0.1:
            raise ValueError("trailing_stop_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_line = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._exit_pending and not self._has_pending():
            self._stop_price = 0.0
        if in_position and self._stop_price <= 0.0:
            self._rebuild_stop(long=is_long)
        stop_hit = in_position and self._stop_hit(high, low, long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, atr_val = signals
        if atr_val is None:
            return
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr_val)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, atr_val)

    def _open(self, side: OrderSide, price: float, atr_val: float) -> None:
        if self._enter(side, price):
            distance = float(self.config.trailing_stop_mult) * atr_val
            self._stop_price = price - distance if side == OrderSide.BUY else price + distance

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_val = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = 0.0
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
        self._stop_price = 0.0
        return False

    def _strategy_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _rebuild_stop(self, *, long: bool) -> None:
        """Restore a missing stop (e.g. after a restart) from the actual average entry."""
        entry = self._strategy_entry()
        atr_val = self._atr.value
        if entry is None or atr_val is None or atr_val <= 0.0:
            return
        distance = float(self.config.trailing_stop_mult) * atr_val
        self._stop_price = entry - distance if long else entry + distance

    def _stop_hit(self, high: float, low: float, *, long: bool) -> bool:
        if self._strategy_entry() is None or self._stop_price <= 0.0:
            # No strategy position record or no rebuildable stop: exit rather than hold unprotected.
            return True
        return low <= self._stop_price if long else high >= self._stop_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _volume_ok(self, volume: float) -> bool:
        if not self.config.use_volume_filter:
            return True
        if len(self._volumes) < self._volumes.maxlen:
            return False
        avg = sum(self._volumes) / len(self._volumes)
        return volume > avg * float(self.config.volume_mult)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_line.update_raw(close)
        self._macd_slow.update_raw(close)
        atr_val = self._atr.update(high, low, close)
        self._volumes.append(volume)
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and self._macd_line.initialized
            and self._macd_slow.initialized
        ):
            self._prev_fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
            self._prev_slow = float(self._ema_slow.value) if self._ema_slow.initialized else None
            return None
        macd_val = float(self._macd_line.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_val)
        if not self._macd_signal.initialized:
            self._prev_fast = float(self._ema_fast.value)
            self._prev_slow = float(self._ema_slow.value)
            return None
        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value)
        macd_hist = macd_val - float(self._macd_signal.value)
        vol_ok = self._volume_ok(volume)
        long_entry = False
        short_entry = False
        if prev_fast is not None and prev_slow is not None:
            long_entry = (
                _crossed_over(prev_fast, prev_slow, fast, slow)
                and rsi_val > float(self.config.rsi_oversold)
                and macd_hist > 0.0
                and vol_ok
            )
            short_entry = (
                _crossed_under(prev_fast, prev_slow, fast, slow)
                and rsi_val < float(self.config.rsi_overbought)
                and macd_hist < 0.0
                and vol_ok
            )
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return long_entry, short_entry, atr_val
        return long_entry, short_entry, atr_val

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._macd_line.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._volumes.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
