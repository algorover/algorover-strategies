from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moving-average-crossover-breakout"


class SignalDirection(Enum):
    """Represent a crossover direction on a completed bar."""

    LONG = "long"
    SHORT = "short"


def crossover_direction(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> SignalDirection | None:
    """Return Pine-compatible crossover or crossunder direction."""
    if current_fast > current_slow and previous_fast <= previous_slow:
        return SignalDirection.LONG
    if current_fast < current_slow and previous_fast >= previous_slow:
        return SignalDirection.SHORT
    return None


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class _SimpleMovingAverage:
    """Maintain an exact rolling arithmetic mean for completed closes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float:
        if not self._values:
            return 0.0
        return self._total / len(self._values)

    def update(self, value: float) -> None:
        self._values.append(value)
        self._total += value
        if len(self._values) > self.period:
            self._total -= self._values.popleft()

    def reset(self) -> None:
        self._values.clear()
        self._total = 0.0


class MovingAverageCrossoverBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the completed-bar SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0025


class MovingAverageCrossoverBreakout(Strategy):
    """Preserve the long-short behavior of FMZ strategy 442532.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. Reversals close
    reduce-only first and open only after ``on_position_closed`` proves the
    account flat with nothing pending. An added ``stop_loss_pct`` stop from the
    actual average entry (not in the source), and a position without an average
    entry, cancel open orders and latch reduce-only closes until flat.
    """

    def __init__(self, config: MovingAverageCrossoverBreakoutConfig) -> None:
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_sma = _SimpleMovingAverage(config.fast_period)
        self.slow_sma = _SimpleMovingAverage(config.slow_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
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
            self._update_averages(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        self._update_averages(close)
        side = self._position_side()
        stop_now = side != 0 and self._stop_triggered(side, bar)
        if stop_now or self._exit_pending:
            if self._latch_exit(side != 0) or stop_now:
                return
        if not self._averages_ready():
            return

        assert self.previous_fast is not None
        assert self.previous_slow is not None
        direction = crossover_direction(
            self.previous_fast,
            self.previous_slow,
            self.fast_sma.value,
            self.slow_sma.value,
        )
        if direction is not None:
            self._enter_or_reverse(direction, close)

    def _stop_triggered(self, side: int, bar: Bar) -> bool:
        """Return whether the added loss stop fired or the position has no average entry."""
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_loss_hit(
            side,
            bar.low.as_double(),
            bar.high.as_double(),
            average_entry,
            float(self.config.stop_loss_pct),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position_side() != 0 or self._has_pending_orders():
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

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _update_averages(self, close: float) -> None:
        """Preserve the last completed values before applying a new close."""
        if self.fast_sma.initialized and self.slow_sma.initialized:
            self.previous_fast = self.fast_sma.value
            self.previous_slow = self.slow_sma.value
        self.fast_sma.update(close)
        self.slow_sma.update(close)

    def _averages_ready(self) -> bool:
        return (
            self.fast_sma.initialized
            and self.slow_sma.initialized
            and self.previous_fast is not None
            and self.previous_slow is not None
        )

    def _enter_or_reverse(self, direction: SignalDirection, price: float) -> None:
        """Keep no-pyramiding; reverse by closing first and opening once flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction is SignalDirection.LONG and is_long) or (
            direction is SignalDirection.SHORT and is_short
        ):
            return

        opposite_position = is_short if direction is SignalDirection.LONG else is_long
        if opposite_position:
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (direction, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry(direction, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: SignalDirection, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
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
        self.previous_fast = None
        self.previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
