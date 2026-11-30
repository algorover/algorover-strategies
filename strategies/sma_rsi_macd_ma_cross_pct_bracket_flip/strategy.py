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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-rsi-macd-ma-cross-pct-bracket-flip"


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
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _MacdEmaSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._prev_macd = self.macd
        self._prev_signal = self.signal
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.macd)
        if not self._signal.initialized:
            return
        self.signal = float(self._signal.value)
        self.initialized = True

    def bullish_cross(self) -> bool:
        return _crossed_over(self._prev_macd, self._prev_signal, self.macd, self.signal)

    def bearish_cross(self) -> bool:
        return _crossed_under(self._prev_macd, self._prev_signal, self.macd, self.signal)


class SmaRsiMacdMaCrossPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 50
    slow_ma_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.04
    trailing_stop_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaRsiMacdMaCrossPctBracketFlip(Strategy):
    """SMA golden cross with RSI and MACD momentum and percent brackets.

    FMZ index 4272 (Multi-Indicator-Synergy-Trading-System-Trend-Momentum-Composite-
    Signal-Strategy.md). Long on SMA50/200 golden cross with RSI below overbought
    and MACD bullish cross; short on death cross with mirrored momentum. Percent
    stop, take-profit and trailing stop at entry. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. Bracket exits close reduce-only through a persistent latch (cancel open
    orders, keep closing until flat with nothing pending). After a restart an open position
    without bracket state rebuilds its brackets from the actual average entry price; a net
    position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch and restart bracket rebuild.
    """

    def __init__(self, config: SmaRsiMacdMaCrossPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.0001 and below 1")
        if not 0.0001 <= config.trailing_stop_pct < 1.0:
            raise ValueError("trailing_stop_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_closes: deque[float] = deque(maxlen=int(config.fast_ma_length))
        self._slow_closes: deque[float] = deque(maxlen=int(config.slow_ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _MacdEmaSignal(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_distance = 0.0
        self._trail_anchor = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending
        if in_position and not exit_now:
            if self._stop_price <= 0.0 and not self._restore_brackets(long=is_long):
                # Position without bracket state or strategy record: exit rather than hold.
                exit_now = True
            else:
                self._ratchet_trail(high=high, low=low, is_long=is_long)
                exit_now = self._bracket_hit(high=high, low=low, is_long=is_long)
        long_sig, short_sig = self._advance(bar, trade=True)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._arm_brackets(long=side == OrderSide.BUY, entry=price)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._clear_brackets()
        self._open(side, price)

    def _restore_brackets(self, *, long: bool) -> bool:
        """Rebuild brackets from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_brackets(long=long, entry=entry)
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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _sma(self, window: deque[float]) -> float | None:
        if len(window) < window.maxlen:
            return None
        return sum(window) / len(window)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast_closes.append(close)
        self._slow_closes.append(close)
        self._rsi.update(close)
        self._macd.update(close)
        long_sig = short_sig = False
        fast_ma = self._sma(self._fast_closes)
        slow_ma = self._sma(self._slow_closes)
        if (
            trade
            and fast_ma is not None
            and slow_ma is not None
            and self._prev_fast is not None
            and self._prev_slow is not None
            and self._rsi.initialized
            and self._macd.initialized
        ):
            golden = self._prev_fast <= self._prev_slow and fast_ma > slow_ma
            death = self._prev_fast >= self._prev_slow and fast_ma < slow_ma
            rsi_val = self._rsi.value
            long_sig = (
                golden
                and rsi_val < float(self.config.rsi_overbought)
                and self._macd.bullish_cross()
            )
            short_sig = (
                death
                and rsi_val > float(self.config.rsi_oversold)
                and self._macd.bearish_cross()
            )
        if fast_ma is not None and slow_ma is not None:
            self._prev_fast = fast_ma
            self._prev_slow = slow_ma
        return long_sig, short_sig

    def _arm_brackets(self, *, long: bool, entry: float) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        trail_pct = float(self.config.trailing_stop_pct)
        self._trail_distance = entry * trail_pct
        if long:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit_price = entry * (1.0 + tp_pct)
            self._trail_anchor = entry * (1.0 - trail_pct)
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit_price = entry * (1.0 - tp_pct)
            self._trail_anchor = entry * (1.0 + trail_pct)

    def _ratchet_trail(self, *, high: float, low: float, is_long: bool) -> None:
        if self._trail_distance <= 0.0:
            return
        if is_long and high > self._trail_anchor + self._trail_distance:
            self._trail_anchor = high - self._trail_distance
            self._stop_price = max(self._stop_price, self._trail_anchor)
        elif not is_long and low < self._trail_anchor - self._trail_distance:
            self._trail_anchor = low + self._trail_distance
            self._stop_price = min(self._stop_price, self._trail_anchor)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_distance = 0.0
        self._trail_anchor = 0.0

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
        self._prev_fast = self._prev_slow = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
