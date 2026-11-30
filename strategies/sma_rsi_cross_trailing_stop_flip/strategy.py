from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-rsi-cross-trailing-stop-flip"


class SmaRsiCrossTrailingStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_long_entry: PositiveFloat = 55.0
    rsi_short_entry: PositiveFloat = 45.0
    rsi_long_exit: PositiveFloat = 80.0
    rsi_short_exit: PositiveFloat = 22.0
    trailing_stop_pct: PositiveFloat = 0.01
    entry_stop_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaRsiCrossTrailingStopFlip(Strategy):
    """SMA crossover with RSI filters and percent trailing stops.

    FMZ index 4192 — Multi-MA-Crossover-with-RSI-Dynamic-Trailing-Stop-Loss-Quantitative-Trading-Strategy.md.
    Long on SMA9/21 cross up with RSI > 55; short mirror below 45. Exits on RSI
    extremes, entry-candle stop (1%), or a 1% trailing stop from close. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    2026-08-18: exit RSI/trailing checks now use current-bar indicator values
    (Pine bar-close semantics; was one bar stale on RSI exits).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. Stop, trailing and RSI exits close reduce-only through a persistent
    latch (cancel open orders, keep closing until flat with nothing pending). After a
    restart an open position without stop state rebuilds its entry stop and trail from the
    actual average entry price; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch and restart stop rebuild.
    """

    def __init__(self, config: SmaRsiCrossTrailingStopFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.trailing_stop_pct < 1.0:
            raise ValueError("trailing_stop_pct must be at least 0.0001 and below 1")
        if not 0.0001 <= config.entry_stop_pct < 1.0:
            raise ValueError("entry_stop_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._long_entry_low = 0.0
        self._short_entry_high = 0.0
        self._long_trailing = 0.0
        self._short_trailing = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        self._update_indicators(close)
        rsi_val = self._rsi_value()

        exit_now = self._exit_pending
        if in_position and not exit_now and not self._has_stop_state(is_long=is_long):
            # Position without stop state (restart/external): rebuild from the actual entry.
            exit_now = not self._restore_stops(is_long=is_long)
        if is_long and rsi_val is not None and not exit_now:
            trail_pct = float(self.config.trailing_stop_pct)
            self._long_trailing = max(
                self._long_trailing,
                close * (1.0 - trail_pct),
            )
            entry_stop = (
                self._long_entry_low > 0.0
                and close < self._long_entry_low * (1.0 - float(self.config.entry_stop_pct))
            )
            exit_now = (
                rsi_val > float(self.config.rsi_long_exit)
                or entry_stop
                or close < self._long_trailing
            )

        if is_short and rsi_val is not None and not exit_now:
            trail_pct = float(self.config.trailing_stop_pct)
            self._short_trailing = min(
                self._short_trailing,
                close * (1.0 + trail_pct),
            )
            entry_stop = (
                self._short_entry_high > 0.0
                and close > self._short_entry_high * (1.0 + float(self.config.entry_stop_pct))
            )
            exit_now = (
                rsi_val < float(self.config.rsi_short_exit)
                or entry_stop
                or close > self._short_trailing
            )

        long_sig, short_sig = self._entry_signals(close)
        self._update_prev_ma()
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, low, high)
            else:
                self._open(OrderSide.BUY, close, low, high)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, low, high)
            else:
                self._open(OrderSide.SELL, close, low, high)

    def _open(self, side: OrderSide, price: float, low: float, high: float) -> None:
        if not self._enter(side, price):
            return
        self._clear_stops()
        trail_pct = float(self.config.trailing_stop_pct)
        if side == OrderSide.BUY:
            self._long_entry_low = low
            self._long_trailing = price * (1.0 - trail_pct)
        else:
            self._short_entry_high = high
            self._short_trailing = price * (1.0 + trail_pct)

    def _flip(self, side: OrderSide, price: float, low: float, high: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price, low, high)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, low, high = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._clear_stops()
        self._open(side, price, low, high)

    def _has_stop_state(self, *, is_long: bool) -> bool:
        if is_long:
            return self._long_entry_low > 0.0 and self._long_trailing > 0.0
        return self._short_entry_high > 0.0 and self._short_trailing > 0.0

    def _restore_stops(self, *, is_long: bool) -> bool:
        """Rebuild the entry stop and trail from the actual average entry after a restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        trail_pct = float(self.config.trailing_stop_pct)
        if is_long:
            self._long_entry_low = entry
            self._long_trailing = max(self._long_trailing, entry * (1.0 - trail_pct))
        else:
            self._short_entry_high = entry
            trail = entry * (1.0 + trail_pct)
            self._short_trailing = min(self._short_trailing, trail) if self._short_trailing > 0.0 else trail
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
        self._clear_stops()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _rsi_value(self) -> float | None:
        if not self._rsi.initialized:
            return None
        return float(self._rsi.value) * 100.0

    def _update_indicators(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)

    def _update_prev_ma(self) -> None:
        if self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)

    def _entry_signals(self, close: float) -> tuple[bool, bool]:
        if not (
            self._fast.initialized
            and self._slow.initialized
            and self._rsi.initialized
        ):
            return False, False
        fast = float(self._fast.value)
        slow = float(self._slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        long_sig = (
            self._prev_fast <= self._prev_slow
            and fast > slow
            and rsi_val > float(self.config.rsi_long_entry)
        )
        short_sig = (
            self._prev_fast >= self._prev_slow
            and fast < slow
            and rsi_val < float(self.config.rsi_short_entry)
        )
        return long_sig, short_sig

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._update_indicators(close)
        long_sig, short_sig = (False, False)
        if trade:
            long_sig, short_sig = self._entry_signals(close)
        self._update_prev_ma()
        return long_sig, short_sig

    def _clear_stops(self) -> None:
        self._long_entry_low = 0.0
        self._short_entry_high = 0.0
        self._long_trailing = 0.0
        self._short_trailing = 0.0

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
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._clear_stops()
        self._exit_pending = False
        self._deferred_entry = None
