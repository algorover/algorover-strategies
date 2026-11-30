from __future__ import annotations

from datetime import UTC
from datetime import date
from datetime import datetime

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "exit-from-specific-entries"
# The source schedule opens at most two tagged legs (EL1 Monday, EL2 Tuesday).
SOURCE_ENTRY_LEGS = 2


class WeekdayEntrySchedule:
    """Return each source order action once on the first bar of a UTC day."""

    def __init__(self) -> None:
        self.last_date: date | None = None

    def update(self, ts_event: int) -> str | None:
        """Return the source entry identifier and action joined by a colon."""
        current = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=UTC).date()
        if current == self.last_date:
            return None
        self.last_date = current
        return {
            0: "ENTER:EL1",
            1: "ENTER:EL2",
            3: "EXIT:EL2",
            4: "EXIT:EL1",
        }.get(current.weekday())


class ExitFromSpecificEntriesConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 395966 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00015


class ExitFromSpecificEntries(Strategy):
    """Build two weekly long entries and close them in source order.

    Managed runtime contract: at most two tagged long legs (EL1, EL2), each sized
    by the shared capital-fraction decision against the Runtime exposure
    snapshot, so the second leg counts the first leg's open exposure. A leg exit
    closes reduce-only the recorded leg quantity, bounded by the actual position.
    The added ``stop_loss_pct`` loss exit (not in the source) is measured from the
    position's average fill on completed bars; a hit, or an open position with
    no recorded legs (e.g. after a restart), cancels orders and latches
    reduce-only closes until actually flat.
    """

    def __init__(self, config: ExitFromSpecificEntriesConfig) -> None:
        super().__init__(config)
        expected = BarType.from_str(f"{config.instrument_id}-1-DAY-LAST-EXTERNAL")
        if config.bar_type.spec.timedelta != expected.spec.timedelta:
            raise ValueError("input bar interval must be one day")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction * SOURCE_ENTRY_LEGS > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x source legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.schedule = WeekdayEntrySchedule()
        self.open_entries: dict[str, float] = {}
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        action = self.schedule.update(bar.ts_event)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        has_position = is_long or is_short
        if not self._exit_pending and has_position and (
            not self.open_entries or is_short or self._stop_hit(bar.low.as_double())
        ):
            self._exit_pending = True
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(has_position)
            return
        if action is None or self._has_pending_orders():
            return
        operation, entry_id = action.split(":", maxsplit=1)
        if operation == "ENTER":
            self._enter(entry_id, bar.close.as_double())
        else:
            self._exit(entry_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average fill; a missing fill latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _position_quantity(self) -> float:
        return sum(abs(float(position.quantity)) for position in self._open_positions())

    def _run_exit_latch(self, has_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.open_entries.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False

    def _enter(self, entry_id: str, price: float) -> None:
        if entry_id in self.open_entries or len(self.open_entries) >= SOURCE_ENTRY_LEGS:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self.open_entries[entry_id] = float(quantity)

    def _exit(self, entry_id: str) -> None:
        if entry_id not in self.open_entries:
            return
        recorded = self.open_entries.pop(entry_id)
        held = self._position_quantity()
        if held <= 0.0:
            return
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(min(recorded, held), round_down=True)
        except ValueError:
            self.log.warning(f"Leg {entry_id} close quantity is invalid; closing the position")
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if float(quantity) <= 0.0:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.schedule = WeekdayEntrySchedule()
        self.open_entries.clear()
        self._exit_pending = False
