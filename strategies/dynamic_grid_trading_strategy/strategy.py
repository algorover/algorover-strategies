from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-grid-trading-strategy"


@dataclass(frozen=True)
class GridActions:
    """Grid transitions returned for one completed bar."""

    transitions: tuple[tuple[str, int], ...]


def evaluate_grid_actions(
    *,
    closes: tuple[float, ...],
    active: list[bool],
    moving_average_length: int,
    grid_deviation: float,
    grid_count: int,
) -> GridActions | None:
    """Update grid ownership and return entry and close grid indices.

    The caller supplies closes including the current bar. The mutable ``active``
    list mirrors the Pine ``order_array`` and is updated in grid-index order.
    """
    if moving_average_length <= 0:
        raise ValueError("moving_average_length must be positive")
    if grid_deviation <= 0.0:
        raise ValueError("grid_deviation must be positive")
    if grid_count < 2:
        raise ValueError("grid_count must be at least 2")
    if len(active) != grid_count:
        raise ValueError("active state length must equal grid_count")
    if len(closes) < moving_average_length:
        return None

    window = closes[-moving_average_length:]
    moving_average = sum(window) / float(moving_average_length)
    lower_bound = moving_average * (1.0 - grid_deviation)
    upper_bound = moving_average * (1.0 + grid_deviation)
    grid_width = (upper_bound - lower_bound) / float(grid_count - 1)
    grid_lines = tuple(lower_bound + grid_width * index for index in range(grid_count))
    close = closes[-1]
    transitions: list[tuple[str, int]] = []

    # Pine evaluates the entry branch before the close branch for every grid index.
    for index, grid_line in enumerate(grid_lines):
        if close < grid_line and not active[index]:
            active[index] = True
            transitions.append(("entry", index))
        if close > grid_line and index != 0 and active[index - 1]:
            active[index - 1] = False
            transitions.append(("close", index - 1))

    return GridActions(transitions=tuple(transitions))


class DynamicGridTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    moving_average_length: PositiveInt = 300
    grid_deviation: PositiveFloat = 0.03
    grid_count: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 13
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DynamicGridTradingStrategy(Strategy):
    """Long-only dynamic SMA grid port of FMZ strategy 433920.

    Each grid owns one entry leg. A close above the next grid line releases that
    leg with a reduce-only sell of the leg's filled size, clamped to the actual
    position, preserving the Pine per-grid state.

    Strategy Refactor V3 (2026-09-25): every leg is sized separately through the
    shared capital-fraction decision with the Runtime exposure snapshot, so legs
    submitted earlier in the same bar are counted once as reserved/open exposure.
    At most ``grid_count`` legs exist and ``order_fraction x grid_count`` must fit
    inside ``max_total_exposure_fraction`` (validated at construction). A rejected
    leg reverts its grid slot so the ledger never claims a leg that was not sent;
    once flat with nothing pending the ledger is reconciled to empty. The added
    ``stop_loss_pct`` loss exit (not in the source) closes the whole position
    reduce-only when a completed bar low breaches the percentage below the actual
    average entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: DynamicGridTradingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.grid_count) < 2:
            raise ValueError("grid_count must be at least 2")
        if int(config.grid_count) > 15:
            raise ValueError("grid_count must be at most 15")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.grid_count) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x grid_count exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.moving_average_length))
        self._active = [False] * int(config.grid_count)
        self._leg_qty = [0.0] * int(config.grid_count)
        self._exit_pending = False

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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        self._closes.append(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if not is_long:
            # Flat with nothing pending: the per-grid ledger must be empty too.
            self._reset_ledger()
        actions = evaluate_grid_actions(
            closes=tuple(self._closes),
            active=self._active,
            moving_average_length=int(self.config.moving_average_length),
            grid_deviation=float(self.config.grid_deviation),
            grid_count=int(self.config.grid_count),
        )
        if actions is None:
            return

        remaining = self._net_position()
        entries_blocked = False
        for action, grid_index in actions.transitions:
            if action == "entry":
                quantity = None if entries_blocked else self._qty(close)
                if quantity is None:
                    # No leg was sent: release the slot so the ledger matches the account.
                    entries_blocked = True
                    self._active[grid_index] = False
                    continue
                self._leg_qty[grid_index] = float(quantity)
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.BUY,
                        quantity=quantity,
                    ),
                )
            else:
                leg = min(self._leg_qty[grid_index], remaining)
                self._leg_qty[grid_index] = 0.0
                if leg <= 0.0:
                    continue
                quantity = self.instrument.make_qty(leg, round_down=True)
                if quantity.as_double() <= 0.0:
                    continue
                remaining -= quantity.as_double()
                self.submit_order(
                    self.order_factory.market(
                        instrument_id=self.config.instrument_id,
                        order_side=OrderSide.SELL,
                        quantity=quantity,
                        reduce_only=True,
                    ),
                )

    def _net_position(self) -> float:
        return max(float(self.portfolio.net_position(self.config.instrument_id)), 0.0)

    def _reset_ledger(self) -> None:
        count = int(self.config.grid_count)
        self._active[:] = [False] * count
        self._leg_qty[:] = [0.0] * count

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_ledger()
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

    def _qty(self, price: float):
        """Size one grid leg from a fresh Runtime snapshot (earlier same-bar legs included)."""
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._reset_ledger()
        self._exit_pending = False
