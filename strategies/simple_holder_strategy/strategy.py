from __future__ import annotations

from dataclasses import dataclass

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "simple-holder-strategy"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)


def max_cycle_buys(close_count: int) -> int:
    """Return the source-bounded buys before a close: one first deal plus ``close_count``."""
    return close_count + 1


@dataclass(frozen=True)
class HolderState:
    """Store the PineScript variables after one completed bar."""

    start_first_deal: bool = True
    done: bool = False
    deal_count: int = 0


def next_holder_action(state: HolderState, close_count: int) -> tuple[str, HolderState]:
    """Return the next action and state using the source branch order.

    The returned action is ``"buy"`` or ``"close"``. The source hard-codes
    its time condition to true, so every accepted completed bar has an action.
    """
    if close_count <= 0:
        raise ValueError("close_count must be positive")

    if not state.start_first_deal and not state.done and state.deal_count < close_count:
        return "close", HolderState(
            start_first_deal=False,
            done=True,
            deal_count=state.deal_count,
        )
    if not state.start_first_deal and state.deal_count < close_count:
        return "buy", HolderState(
            start_first_deal=False,
            done=state.done,
            deal_count=state.deal_count + 1,
        )
    if state.start_first_deal and state.deal_count <= close_count:
        return "buy", HolderState(
            start_first_deal=False,
            done=state.done,
            deal_count=state.deal_count,
        )
    if state.deal_count >= close_count:
        return "close", HolderState(
            start_first_deal=True,
            done=state.done,
            deal_count=0,
        )
    raise RuntimeError("holder state did not match a source branch")


class SimpleHolderConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for periodic managed-fraction long purchases."""

    instrument_id: InstrumentId
    bar_type: BarType
    close_count: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 3650.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00273973
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0264


class SimpleHolder(Strategy):
    """Reproduce the source's completed-bar DCA and reset lifecycle.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 10 USDT
    ``order_notional`` is a managed ``order_fraction`` of ``initial_capital x leverage``;
    every DCA buy is sized through the shared capital-fraction decision with the Runtime
    exposure snapshot (one buy per bar). The source state machine bounds a cycle at
    ``close_count + 1`` buys before its close, and that many legs must fit the exposure
    envelope. Added ``stop_loss_pct`` loss exit from the actual average fill on completed
    bars; it (or a position without an average entry, e.g. after a restart) cancels open
    orders and latches reduce-only closes until flat without advancing the state machine.
    """

    def __init__(self, config: SimpleHolderConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * max_cycle_buys(int(config.close_count)) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x (close_count + 1) exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._state = HolderState()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            if self._latch_exit(is_long):
                return
        if self._has_pending_orders():
            return

        action, next_state = next_holder_action(self._state, self.config.close_count)
        if action == "close":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._state = next_state
            return

        quantity = self._order_quantity(bar.close.as_double())
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._state = next_state

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _order_quantity(self, price: float):
        """Size one DCA buy from the Runtime snapshot; never assume flat exposure."""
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

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._state = HolderState()
        self._exit_pending = False
