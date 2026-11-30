"""Long-only adaptive grid strategy migrated from FMZ PineScript 440879."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import Iterable

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "self-adaptive-quant-grid"


@dataclass(frozen=True)
class GridAction:
    """A requested position change for one virtual grid slot."""

    side: OrderSide
    slot: int
    quantity: float


def calculate_bounds(
    closes: Iterable[float],
    source: str,
    lookback: int,
    deviation: float,
) -> tuple[float, float]:
    """Return the lower and upper bounds calculated from recent closes."""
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
    """Return evenly spaced grid lines, including both bounds."""
    if quantity < 3 or quantity > 15:
        raise ValueError("grid_quantity must be between 3 and 15")
    width = (upper - lower) / (quantity - 1)
    return [lower + width * index for index in range(quantity)]


class AdaptiveGridState:
    """Track PineScript-style virtual entries while grid prices move."""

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
        allocation_capital: float,
        closes: Iterable[float] = (),
    ) -> None:
        if allocation_capital <= 0.0:
            raise ValueError("allocation_capital must be positive")
        self.auto_bounds = auto_bounds
        self.bound_source = bound_source
        self.bound_lookback = bound_lookback
        self.bound_deviation = bound_deviation
        self.upper_bound = upper_bound
        self.lower_bound = lower_bound
        self.grid_quantity = grid_quantity
        self.allocation_capital = allocation_capital
        self.closes: deque[float] = deque(closes, maxlen=max(bound_lookback, 1))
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
        """Return slot actions using the prior grid, then refresh auto bounds."""
        if close <= 0.0:
            raise ValueError("close must be positive")
        actions: list[GridAction] = []
        per_slot_cash = self.allocation_capital / (self.grid_quantity - 1)
        for index, line in enumerate(self.grid_lines):
            if close < line and self.slot_quantities[index] == 0.0 and index < self.grid_quantity - 1:
                quantity = per_slot_cash / close
                self.slot_quantities[index] = quantity
                actions.append(GridAction(OrderSide.BUY, index, quantity))
            if close > line and index != 0 and self.slot_quantities[index - 1] > 0.0:
                slot = index - 1
                quantity = self.slot_quantities[slot]
                self.slot_quantities[slot] = 0.0
                actions.append(GridAction(OrderSide.SELL, slot, quantity))
        if self.auto_bounds:
            self.closes.append(close)
            self.grid_lines = self._current_grid()
        return actions

    def set_slot(self, slot: int, quantity: float) -> None:
        """Record the quantity actually submitted for a slot (0 when sizing rejected it)."""
        self.slot_quantities[slot] = quantity

    def clear_slots(self) -> None:
        self.slot_quantities = [0.0] * self.grid_quantity


class SelfAdaptiveQuantGridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    auto_bounds: bool = True
    bound_source: str = "high_low"
    bound_lookback: PositiveInt = 250
    bound_deviation: float = 0.10
    upper_bound: PositiveFloat = 0.285
    lower_bound: PositiveFloat = 0.225
    grid_quantity: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 11
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.142857
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SelfAdaptiveQuantGrid(Strategy):
    """Execute each virtual grid slot as a market position adjustment.

    Changelog 2026-09-26: Strategy Refactor V3. The source splits ``allocation_capital``
    evenly over the ``grid_quantity - 1`` buy slots; each slot is now a managed
    ``order_fraction`` (1/7 at the preset) of ``initial_capital x leverage`` sized by its
    own shared capital-fraction decision with the Runtime exposure snapshot. Slots
    bought on the same bar count the earlier slots of that bar as reserved exposure. The
    source bounds the legs at ``grid_quantity - 1``; ``order_fraction x (grid_quantity - 1)``
    must fit ``max_total_exposure_fraction`` <= 1 (validated). A rejected slot stays
    unfilled. Slot exits sell the recorded slot quantity reduce-only, capped by the
    actual long position. Added ``stop_loss_pct`` loss exit (not in the source): a
    completed bar low at or below the percentage under the actual average entry (or a
    position without one, e.g. after a restart) cancels open orders, clears the slots and
    latches reduce-only closes until flat with nothing pending.

    Changelog 2026-11-18: all slots bought on one bar go out as a single market order of
    their summed quantity, submitted before that bar's slot sells, because the Live
    Runtime denies an opening while an earlier order is unconfirmed. A denied, rejected,
    canceled or expired buy shrinks its slots to the filled share, so the slot ledger
    follows the actual position.
    """

    def __init__(self, config: SelfAdaptiveQuantGridConfig) -> None:
        super().__init__(config)
        if not 3 <= int(config.grid_quantity) <= 15:
            raise ValueError("grid_quantity must be between 3 and 15")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * (int(config.grid_quantity) - 1) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x (grid_quantity - 1) exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._historical_closes: deque[float] = deque(maxlen=int(config.bound_lookback))
        self._grid: AdaptiveGridState | None = None
        self._exit_pending = False
        # Open buy orders by client order id: the (slot, quantity) legs each one bought.
        self._slot_orders: dict[str, tuple[tuple[int, float], ...]] = {}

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
        closes = list(self._historical_closes) or [first_close]
        c = self.config
        self._grid = AdaptiveGridState(
            auto_bounds=bool(c.auto_bounds),
            bound_source=str(c.bound_source),
            bound_lookback=int(c.bound_lookback),
            bound_deviation=float(c.bound_deviation),
            upper_bound=float(c.upper_bound),
            lower_bound=float(c.lower_bound),
            grid_quantity=int(c.grid_quantity),
            # Virtual source cash; real slot quantities come from the managed sizing.
            allocation_capital=float(c.initial_capital * c.leverage * c.order_fraction * (int(c.grid_quantity) - 1)),
            closes=closes,
        )

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        close = bar.close.as_double()
        if self._grid is None:
            self._initialize_grid(close)
        if self._grid is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            if self._latch_exit(is_long):
                # Keep the adaptive bounds current without trading.
                self._grid.process_close(close)
                self._grid.clear_slots()
                return
            is_long = False
        if not is_long and not self._has_pending():
            # Flat with nothing pending: the slot ledger must be empty too.
            self._grid.clear_slots()
        remaining = self._net_long()
        buy_slots: list[int] = []
        sell_quantities: list[float] = []
        for action in self._grid.process_close(close):
            if action.side == OrderSide.BUY:
                buy_slots.append(action.slot)
            else:
                sell_quantities.append(action.quantity)
        # Buy first: the Runtime counts an in-flight reduce-only sell as an unconfirmed
        # order and would deny the buy behind it, while it never denies reduce-only orders.
        # Sells stay capped by the long held before this bar's buy.
        if buy_slots:
            self._buy_slots(close, buy_slots)
        for quantity in sell_quantities:
            remaining -= self._sell_slot(quantity, remaining)

    def _buy_slots(self, price: float, slots: list[int]) -> None:
        """Buy every slot opened on this bar with one market order.

        The Runtime admits one unconfirmed opening per instrument, so a second order on the
        same bar is denied. Each slot is still sized on its own, counting the earlier slots
        of this bar as reserved, and the order quantity is their sum.
        """
        assert self._grid is not None and self.instrument is not None
        legs: list[tuple[int, float]] = []
        same_bar_notional = 0.0
        for slot in slots:
            quantity = self._qty(price, same_bar_notional)
            if quantity is None:
                self._grid.set_slot(slot, 0.0)
                continue
            legs.append((slot, float(quantity)))
            same_bar_notional += float(quantity) * price * float(self.instrument.multiplier)
        if not legs:
            return
        total = sum((Decimal(str(quantity)) for _, quantity in legs), Decimal(0))
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=self.instrument.make_qty(total, round_down=True),
        )
        # Record before submitting: a denial is delivered while submit_order runs.
        for slot, quantity in legs:
            self._grid.set_slot(slot, quantity)
        self._slot_orders[str(order.client_order_id)] = tuple(legs)
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        order = self.cache.order(event.client_order_id)
        if order is None or order.is_closed:
            self._slot_orders.pop(str(event.client_order_id), None)

    def on_order_denied(self, event) -> None:
        self._release_slots(event.client_order_id, "denied")

    def on_order_rejected(self, event) -> None:
        self._release_slots(event.client_order_id, "rejected")

    def on_order_canceled(self, event) -> None:
        self._release_slots(event.client_order_id, "canceled")

    def on_order_expired(self, event) -> None:
        self._release_slots(event.client_order_id, "expired")

    def _release_slots(self, client_order_id, reason: str) -> None:
        """Shrink a closed buy order's slots to the share it filled (nothing when denied).

        A slot already sold or cleared since the order was sent keeps its current value.
        """
        legs = self._slot_orders.pop(str(client_order_id), None)
        if not legs or self._grid is None:
            return
        order = self.cache.order(client_order_id)
        ordered = sum(quantity for _, quantity in legs)
        filled = float(order.filled_qty) if order is not None else 0.0
        ratio = min(filled / ordered, 1.0) if ordered > 0.0 else 0.0
        for slot, quantity in legs:
            if self._grid.slot_quantities[slot] == quantity:
                self._grid.set_slot(slot, quantity * ratio)
        self.log.warning(
            f"Grid buy {client_order_id} {reason}: slots {[slot for slot, _ in legs]} "
            f"kept {ratio:.0%} of their quantity",
        )

    def _sell_slot(self, slot_quantity: float, remaining: float) -> float:
        """Sell one slot's recorded quantity reduce-only, capped by the actual long."""
        assert self.instrument is not None
        raw = min(slot_quantity, remaining)
        if raw <= 0.0:
            return 0.0
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return 0.0
        if quantity.as_double() <= 0.0:
            return 0.0
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        return quantity.as_double()

    def _net_long(self) -> float:
        return max(float(self.portfolio.net_position(self.config.instrument_id)), 0.0)

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        if avg is None or avg <= 0.0:
            # Net position without an average entry (e.g. restart): exit rather than hold.
            return True
        return bar.low.as_double() * 100.0 <= avg * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, same_bar_notional: float = 0.0):
        """Size one grid slot from the Runtime snapshot plus this bar's earlier slots.

        Earlier slots of the bar are not submitted yet, so the snapshot cannot hold them;
        their notional is added to the reserved exposure.
        """
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            reserved = snapshot.reserved_open_order_exposure + same_bar_notional
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._historical_closes.clear()
        self._grid = None
        self._exit_pending = False
        self._slot_orders.clear()
