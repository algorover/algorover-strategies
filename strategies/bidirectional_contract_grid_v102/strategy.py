from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


NANOSECONDS_PER_MINUTE = 60_000_000_000


def entry_multiplier(step: int, max_legs: int) -> float:
    """Return the bounded doubling multiplier for one grid leg."""
    if step < 0 or step >= max_legs:
        raise ValueError("grid step must be inside the configured leg limit")
    return float(2**step)


def next_entry_price(price: float, ratio_pct: float, *, is_long: bool) -> float:
    """Return the next averaging threshold for one side of the grid."""
    direction = -1.0 if is_long else 1.0
    return price * (1.0 + direction * ratio_pct / 100.0)


def take_profit_price(price: float, ratio_pct: float, *, is_long: bool) -> float:
    """Return the independent take-profit threshold for a filled grid leg."""
    direction = 1.0 if is_long else -1.0
    return price * (1.0 + direction * ratio_pct / 100.0)


@dataclass
class GridLeg:
    entry_price: float
    take_profit_price: float
    quantity: float
    position_id: object | None
    exit_pending: bool = False
    closed: bool = False


@dataclass
class SideState:
    is_long: bool
    next_entry: float = 0.0
    step: int = 0
    empty_since_ns: int | None = None

    def entry_triggered(self, price: float) -> bool:
        return price <= self.next_entry if self.is_long else price >= self.next_entry

    def exit_triggered(self, price: float, leg: GridLeg) -> bool:
        return price >= leg.take_profit_price if self.is_long else price <= leg.take_profit_price


@dataclass
class PendingEntry:
    side: SideState
    order: object
    submitted_ns: int
    initial: bool


class BidirectionalContractGridV102Config(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    max_grid_legs_per_side: PositiveInt = 6
    take_profit_ratio_pct: PositiveFloat = 1.0
    add_ratio_pct: PositiveFloat = 1.5
    reentry_ratio_pct: PositiveFloat = 1.0
    entry_timeout_minutes: PositiveFloat = 30.0
    empty_reset_minutes: PositiveFloat = 30.0
    check_interval_minutes: PositiveFloat = 10.0
    warmup_days: int = 0


class BidirectionalContractGridV102(Strategy):
    """Run independent long and short averaging grids on one hedging account.

    FMZ strategy 293325 opens both directions at the first observed price. Each
    side adds at a fixed percentage move, doubles through a fixed quantity
    ladder, and closes every leg at its own take-profit threshold. Filled legs
    retain their hedging position IDs so an exit reduces the matching position
    instead of opening an offsetting leg.

    The FMZ loop polls once per minute and submits orders at the latest ticker
    price. This port maps each poll to a 1-minute LAST bar and uses market orders
    at the bar event so fill handling remains event-driven.
    """

    def __init__(self, config: BidirectionalContractGridV102Config) -> None:
        super().__init__(config)
        maximum_multiplier = 2.0 * (2 ** int(config.max_grid_legs_per_side) - 1)
        if float(config.order_fraction) * maximum_multiplier > float(
            config.max_total_exposure_fraction
        ):
            raise ValueError(
                "two-sided grid envelope exceeds max_total_exposure_fraction",
            )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._long = SideState(is_long=True)
        self._short = SideState(is_long=False)
        self._legs: list[GridLeg] = []
        self._pending_entries: dict[str, PendingEntry] = {}
        self._pending_exits: dict[str, GridLeg] = {}
        self._initialized = False
        self._last_check_ns: int | None = None
        self._last_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if self.config.warmup_days > 0:
            self.request_bars(
                self.signal_bar_type,
                start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
            )
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        price = bar.close.as_double()
        now_ns = bar.ts_event
        self._last_price = price
        self._expire_entries(price, now_ns)

        if not self._initialized:
            self._submit_entry(self._long, price, now_ns, initial=True)
            self._submit_entry(self._short, price, now_ns, initial=True)
            self._initialized = True
            return

        self._try_add(self._long, price, now_ns)
        self._try_add(self._short, price, now_ns)
        self._try_exits(self._long, price)
        self._try_exits(self._short, price)
        self._check_empty_sides(price, now_ns)

    def _try_add(self, side: SideState, price: float, now_ns: int) -> None:
        if (
            side.step >= int(self.config.max_grid_legs_per_side)
            or self._has_pending_entry(side)
            or not side.entry_triggered(price)
        ):
            return
        self._submit_entry(side, price, now_ns, initial=False)

    def _submit_entry(self, side: SideState, price: float, now_ns: int, *, initial: bool) -> None:
        if side.step >= int(self.config.max_grid_legs_per_side):
            return
        quantity = self._entry_quantity(price, side.step)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side.is_long else OrderSide.SELL,
            quantity=quantity,
        )
        self._pending_entries[str(order.client_order_id)] = PendingEntry(
            side=side,
            order=order,
            submitted_ns=now_ns,
            initial=initial,
        )
        self.submit_order(order)

    def _try_exits(self, side: SideState, price: float) -> None:
        for leg in self._legs:
            if leg.closed or leg.exit_pending or side.is_long != (leg.quantity > 0.0):
                continue
            if not side.exit_triggered(price, leg):
                continue
            quantity = self._make_quantity(abs(leg.quantity))
            if quantity is None:
                continue
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if side.is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            )
            leg.exit_pending = True
            self._pending_exits[str(order.client_order_id)] = leg
            self.submit_order(order, position_id=leg.position_id)

    def on_order_filled(self, event) -> None:
        key = str(event.client_order_id)
        pending = self._pending_entries.pop(key, None)
        if pending is not None:
            fill_price = event.last_px.as_double()
            fill_quantity = float(event.last_qty)
            signed_quantity = fill_quantity if pending.side.is_long else -fill_quantity
            self._legs.append(
                GridLeg(
                    entry_price=fill_price,
                    take_profit_price=take_profit_price(
                        fill_price,
                        float(self.config.take_profit_ratio_pct),
                        is_long=pending.side.is_long,
                    ),
                    quantity=signed_quantity,
                    position_id=event.position_id,
                ),
            )
            pending.side.next_entry = next_entry_price(
                fill_price,
                float(self.config.add_ratio_pct),
                is_long=pending.side.is_long,
            )
            pending.side.step += 1
            pending.side.empty_since_ns = None
            return

        leg = self._pending_exits.pop(key, None)
        if leg is None:
            return
        leg.closed = True
        leg.exit_pending = False
        side = self._long if leg.quantity > 0.0 else self._short
        side.step = max(0, side.step - 1)
        if self._last_price is not None:
            side.next_entry = next_entry_price(
                self._last_price,
                float(self.config.reentry_ratio_pct),
                is_long=side.is_long,
            )
        if side.step == 0:
            side.empty_since_ns = event.ts_event

    def on_order_rejected(self, event) -> None:
        self._release_pending(str(event.client_order_id))

    def on_order_canceled(self, event) -> None:
        self._release_pending(str(event.client_order_id))

    def _release_pending(self, key: str) -> None:
        self._pending_entries.pop(key, None)
        leg = self._pending_exits.pop(key, None)
        if leg is not None:
            leg.exit_pending = False

    def _expire_entries(self, price: float, now_ns: int) -> None:
        timeout_ns = int(float(self.config.entry_timeout_minutes) * NANOSECONDS_PER_MINUTE)
        for key, pending in list(self._pending_entries.items()):
            if pending.initial or now_ns < pending.submitted_ns + timeout_ns:
                continue
            self.cancel_order(pending.order)
            self._pending_entries.pop(key, None)
            pending.side.next_entry = next_entry_price(
                price,
                float(self.config.add_ratio_pct),
                is_long=pending.side.is_long,
            )

    def _check_empty_sides(self, price: float, now_ns: int) -> None:
        interval_ns = int(float(self.config.check_interval_minutes) * NANOSECONDS_PER_MINUTE)
        if self._last_check_ns is not None and now_ns < self._last_check_ns + interval_ns:
            return
        self._last_check_ns = now_ns
        reset_ns = int(float(self.config.empty_reset_minutes) * NANOSECONDS_PER_MINUTE)
        for side in (self._long, self._short):
            if side.empty_since_ns is None or now_ns < side.empty_since_ns + reset_ns:
                continue
            side.next_entry = next_entry_price(
                price,
                float(self.config.add_ratio_pct),
                is_long=side.is_long,
            )

    def _has_pending_entry(self, side: SideState) -> bool:
        return any(pending.side is side for pending in self._pending_entries.values())

    def _make_quantity(self, raw_quantity: float):
        assert self.instrument is not None
        try:
            return round_order_quantity(
                raw_quantity=raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
        except OrderSizingError:
            return None

    def _entry_quantity(self, price: float, step: int):
        assert self.instrument is not None
        local_reserved = sum(
            pending.order.quantity.as_double()
            * price
            * float(self.instrument.multiplier)
            for pending in self._pending_entries.values()
        )
        size_multiplier = entry_multiplier(
            step,
            int(self.config.max_grid_legs_per_side),
        )
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=size_multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=max(reserved, local_reserved),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bidirectional_contract_grid_v102",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bidirectional_contract_grid_v102",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "strategy_size_multiplier": size_multiplier,
                "target_notional": decision.target_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._long = SideState(is_long=True)
        self._short = SideState(is_long=False)
        self._legs.clear()
        self._pending_entries.clear()
        self._pending_exits.clear()
        self._initialized = False
        self._last_check_ns = None
        self._last_price = None
