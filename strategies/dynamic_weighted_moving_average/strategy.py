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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-weighted-moving-average"


class SignalDirection(Enum):
    """Represent a qualified crossover direction from a completed bar."""

    LONG = "long"
    SHORT = "short"


def crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    close: float,
    ema: float,
) -> SignalDirection | None:
    """Return the Pine crossover direction after applying its EMA filter."""
    if previous_fast <= previous_slow and fast > slow and close > ema:
        return SignalDirection.LONG
    if previous_fast >= previous_slow and fast < slow and close < ema:
        return SignalDirection.SHORT
    return None


class _SimpleMovingAverageState:
    """Maintain the exact arithmetic mean for a fixed completed-bar window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float:
        if not self._values:
            return 0.0
        return self._sum / len(self._values)

    def update(self, value: float) -> None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class DynamicWeightedMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the filtered fast and slow SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 5
    slow_period: PositiveInt = 10
    ema_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0000751
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00012


class DynamicWeightedMovingAverage(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 436113.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (replacing the legacy fixed quantity). An
    opposite crossover cancels open orders, closes the position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from
    the actual average entry price, then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicWeightedMovingAverageConfig) -> None:
        if not config.fast_period < config.slow_period:
            raise ValueError("SMA periods must satisfy fast_period < slow_period")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_sma = _SimpleMovingAverageState(config.fast_period)
        self.slow_sma = _SimpleMovingAverageState(config.slow_period)
        self.ema = ExponentialMovingAverage(config.ema_period)
        self._exit_pending = False
        self._deferred_entry: tuple[SignalDirection, float] | None = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        direction = self._advance(close)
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
        if direction is not None:
            self._enter_or_reverse(direction, close)

    def _advance(self, close: float) -> SignalDirection | None:
        """Update indicators with one completed bar and return its crossover direction."""
        previous_fast = self.fast_sma.value if self.fast_sma.initialized else None
        previous_slow = self.slow_sma.value if self.slow_sma.initialized else None
        self._update_indicators(close)
        if not self._indicators_initialized() or previous_fast is None or previous_slow is None:
            return None
        return crossover_signal(
            previous_fast,
            previous_slow,
            self.fast_sma.value,
            self.slow_sma.value,
            close,
            self.ema.value,
        )

    def _update_indicators(self, close: float) -> None:
        """Update every indicator once for the completed source bar."""
        self.fast_sma.update(close)
        self.slow_sma.update(close)
        self.ema.update_raw(close)

    def _indicators_initialized(self) -> bool:
        return self.fast_sma.initialized and self.slow_sma.initialized and self.ema.initialized

    def _enter_or_reverse(self, direction: SignalDirection, price: float) -> None:
        """Match Pine's no-pyramiding entries; reverse by closing first, then opening flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_aligned = is_long if direction is SignalDirection.LONG else is_short
        opposite_position = is_short if direction is SignalDirection.LONG else is_long
        if already_aligned:
            return
        if opposite_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry(direction, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(direction, price)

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

    def _submit_entry(self, direction: SignalDirection, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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
        self.fast_sma.reset()
        self.slow_sma.reset()
        self.ema.reset()
        self._exit_pending = False
        self._deferred_entry = None
