"""Long-only real-time K-line tracking grid migrated from FMZ 440716."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class GridAction:
    """A position change for one independently tracked grid entry."""

    side: OrderSide
    slot: int
    quantity: float


def calculate_bounds(
    closes: Iterable[float],
    source: str,
    lookback: int,
    deviation: float,
) -> tuple[float, float]:
    """Return lower and upper bounds using the FMZ close-price formulas."""
    values = list(closes)
    if lookback < 1:
        raise ValueError("bound_lookback must be at least 1")
    window = values[-lookback:]
    if not window:
        raise ValueError("at least one close is required")
    if source == "high_low":
        return min(window) * (1.0 - deviation), max(window) * (1.0 + deviation)
    if source == "average":
        average = sum(window) / len(window)
        return average * (1.0 - deviation), average * (1.0 + deviation)
    raise ValueError("bound_source must be 'high_low' or 'average'")


def build_grid(lower: float, upper: float, quantity: int) -> list[float]:
    """Return the source grid with both bounds included."""
    if quantity < 2 or quantity > 999:
        raise ValueError("grid_quantity must be between 2 and 999")
    width = (upper - lower) / (quantity - 1)
    return [lower + width * index for index in range(quantity)]


class TrackingGridState:
    """Track FMZ entry IDs as virtual slots while auto bounds move."""

    def __init__(
        self,
        *,
        auto_bounds: bool,
        bound_source: str,
        bound_lookback: int,
        bound_deviation: float,
        upper_bound: float,
        lower_bound: float,
        grid_quantity: int,
        initial_balance: float,
        closes: Iterable[float] = (),
        current_close_included: bool = False,
    ) -> None:
        if initial_balance <= 0.0:
            raise ValueError("initial_balance must be positive")
        self.auto_bounds = auto_bounds
        self.bound_source = bound_source
        self.bound_lookback = bound_lookback
        self.bound_deviation = bound_deviation
        self.upper_bound = upper_bound
        self.lower_bound = lower_bound
        self.grid_quantity = grid_quantity
        self.initial_balance = initial_balance
        self.closes: deque[float] = deque(closes, maxlen=max(bound_lookback, 1))
        self._current_close_included = current_close_included
        self.slot_quantities = [0.0] * grid_quantity
        self.grid_lines = self._current_grid()

    def _current_grid(self) -> list[float]:
        lower, upper = self.lower_bound, self.upper_bound
        if self.auto_bounds:
            lower, upper = calculate_bounds(
                self.closes,
                self.bound_source,
                self.bound_lookback,
                self.bound_deviation,
            )
        return build_grid(lower, upper, self.grid_quantity)

    def process_close(self, close: float) -> list[GridAction]:
        """Return actions from the prior grid, then refresh automatic bounds."""
        if close <= 0.0:
            raise ValueError("close must be positive")
        actions: list[GridAction] = []
        cash_per_slot = self.initial_balance / (self.grid_quantity - 1)
        for index, line in enumerate(self.grid_lines):
            if close < line and self.slot_quantities[index] == 0.0 and index < self.grid_quantity - 1:
                quantity = cash_per_slot / close
                self.slot_quantities[index] = quantity
                actions.append(GridAction(OrderSide.BUY, index, quantity))
            if close > line and index != 0 and self.slot_quantities[index - 1] > 0.0:
                slot = index - 1
                quantity = self.slot_quantities[slot]
                self.slot_quantities[slot] = 0.0
                actions.append(GridAction(OrderSide.SELL, slot, quantity))
        if self.auto_bounds:
            if self._current_close_included:
                self._current_close_included = False
            else:
                self.closes.append(close)
            self.grid_lines = self._current_grid()
        return actions


class RealtimeKlineTrackingGridConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    auto_bounds: bool = True
    bound_source: str = "high_low"
    bound_lookback: PositiveInt = 250
    bound_deviation: float = 0.10
    upper_bound: PositiveFloat = 0.285
    lower_bound: PositiveFloat = 0.225
    grid_quantity: PositiveInt = 30
    initial_balance: PositiveFloat = 100.0
    warmup_days: PositiveInt = 21


class RealtimeKlineTrackingGrid(Strategy):
    """Execute each FMZ grid entry as a net position adjustment."""

    def __init__(self, config: RealtimeKlineTrackingGridConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._historical_closes: deque[float] = deque(maxlen=int(config.bound_lookback))
        self._grid: TrackingGridState | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._historical_closes.append(data.close.as_double())

    def _initialize_grid(self, first_close: float) -> None:
        # PineScript includes the current close in its first rolling bound.
        closes = deque(self._historical_closes, maxlen=int(self.config.bound_lookback))
        closes.append(first_close)
        self._grid = TrackingGridState(
            auto_bounds=bool(self.config.auto_bounds),
            bound_source=str(self.config.bound_source),
            bound_lookback=int(self.config.bound_lookback),
            bound_deviation=float(self.config.bound_deviation),
            upper_bound=float(self.config.upper_bound),
            lower_bound=float(self.config.lower_bound),
            grid_quantity=int(self.config.grid_quantity),
            initial_balance=float(self.config.initial_balance),
            closes=closes,
            current_close_included=True,
        )

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        close = bar.close.as_double()
        if self._grid is None:
            self._initialize_grid(close)
        if self._grid is None:
            return
        for action in self._grid.process_close(close):
            self._submit_action(action)

    def _submit_action(self, action: GridAction) -> None:
        if self.instrument is None:
            return
        try:
            quantity = self.instrument.make_qty(action.quantity, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=action.side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._historical_closes.clear()
        self._grid = None
