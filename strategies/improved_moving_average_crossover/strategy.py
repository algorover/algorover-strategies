from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "improved-moving-average-crossover"


class SignalDirection(Enum):
    """Represent a direction generated from one completed source bar."""

    LONG = "long"
    SHORT = "short"


def crossover(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
    """Return Pine-compatible crossover state for two completed-bar values."""
    return current_left > current_right and previous_left <= previous_right


def crossunder(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
    """Return Pine-compatible crossunder state for two completed-bar values."""
    return current_left < current_right and previous_left >= previous_right


def signal_direction(
    fast_ma: float,
    slow_ma: float,
    trend_ma: float,
    previous_fast_ma: float,
    previous_slow_ma: float,
    previous_trend_ma: float,
) -> SignalDirection | None:
    """Return a signal only when both source cross conditions occur together."""
    fast_crosses_up = crossover(fast_ma, slow_ma, previous_fast_ma, previous_slow_ma)
    slow_crosses_up = crossover(slow_ma, trend_ma, previous_slow_ma, previous_trend_ma)
    if fast_crosses_up and slow_crosses_up:
        return SignalDirection.LONG

    fast_crosses_down = crossunder(fast_ma, slow_ma, previous_fast_ma, previous_slow_ma)
    slow_crosses_down = crossunder(slow_ma, trend_ma, previous_slow_ma, previous_trend_ma)
    if fast_crosses_down and slow_crosses_down:
        return SignalDirection.SHORT
    return None


class RollingSMA:
    """Maintain a fixed-period simple moving average from raw close values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float | None:
        if not self.initialized:
            return None
        return self._sum / self.period

    def update_raw(self, value: float) -> None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class ImprovedMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the three-SMA simultaneous crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 9
    slow_period: PositiveInt = 21
    trend_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0768


class ImprovedMovingAverageCrossover(Strategy):
    """Preserve the completed one-minute bar behavior of FMZ strategy 434467.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1-unit quantity is mapped to
    ``order_fraction``). An opposite signal cancels open orders and closes the open
    position reduce-only first, deferring the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: ImprovedMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast_ma = RollingSMA(config.fast_period)
        self.slow_ma = RollingSMA(config.slow_period)
        self.trend_ma = RollingSMA(config.trend_period)
        self.previous_averages: tuple[float, float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_averages(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous = self.previous_averages
        current = self._update_averages(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if previous is None or current is None:
            return

        direction = signal_direction(*current, *previous)
        if direction is None:
            return

        close = bar.close.as_double()
        if direction is SignalDirection.LONG:
            self._enter_or_reverse(direction, is_long, is_short, close)
        else:
            self._enter_or_reverse(direction, is_short, is_long, close)

    def _update_averages(self, close: float) -> tuple[float, float, float] | None:
        """Update all SMAs and return current values once every window is ready."""
        self.fast_ma.update_raw(close)
        self.slow_ma.update_raw(close)
        self.trend_ma.update_raw(close)
        if not (self.fast_ma.initialized and self.slow_ma.initialized and self.trend_ma.initialized):
            return None

        current = (self.fast_ma.value, self.slow_ma.value, self.trend_ma.value)
        assert all(value is not None for value in current)
        ready = (float(current[0]), float(current[1]), float(current[2]))
        self.previous_averages = ready
        return ready

    def _enter_or_reverse(
        self,
        direction: SignalDirection,
        already_aligned: bool,
        opposite_position: bool,
        price: float,
    ) -> None:
        """Preserve Pine's no-pyramiding entry; reverse by closing first, then opening."""
        if already_aligned:
            return
        side = OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL
        if opposite_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry; also rebuilds the stop after restart."""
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ma.reset()
        self.slow_ma.reset()
        self.trend_ma.reset()
        self.previous_averages = None
        self._exit_pending = False
        self._deferred_entry = None
