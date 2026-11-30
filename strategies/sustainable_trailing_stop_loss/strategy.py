from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionDirection = Literal["LONG", "SHORT"]


STRATEGY_SLUG = "sustainable-trailing-stop-loss"


@dataclass(frozen=True)
class TrailingState:
    """Store the source reference price and active stop price."""

    updated_entry_price: float
    stop_loss_price: float


def initial_trailing_state(
    entry_price: float,
    initial_stop_loss_percent: float,
    position_type: PositionDirection,
) -> TrailingState:
    """Create the initial stop at the configured percentage from entry."""
    direction = -1.0 if position_type == "LONG" else 1.0
    stop_price = entry_price * (1.0 + direction * initial_stop_loss_percent / 100.0)
    return TrailingState(updated_entry_price=entry_price, stop_loss_price=stop_price)


def stop_was_crossed(
    close: float,
    stop_loss_price: float,
    position_type: PositionDirection,
) -> bool:
    """Evaluate the source's close-based stop condition."""
    if position_type == "LONG":
        return close <= stop_loss_price
    return close >= stop_loss_price


def advance_trailing_state(
    state: TrailingState,
    close: float,
    initial_stop_loss_percent: float,
    position_type: PositionDirection,
) -> TrailingState:
    """Apply the source's strict one-percent recursive trailing update."""
    percentage = (close - state.updated_entry_price) / state.updated_entry_price * 100.0
    if position_type == "LONG" and percentage > 1.0:
        adjusted_percent = -initial_stop_loss_percent + percentage - 1.0
        candidate = state.updated_entry_price * (1.0 + adjusted_percent / 100.0)
        stop_price = max(state.stop_loss_price, candidate)
        return TrailingState(updated_entry_price=stop_price, stop_loss_price=stop_price)
    if position_type == "SHORT" and percentage < -1.0:
        adjusted_percent = initial_stop_loss_percent + percentage + 1.0
        candidate = state.updated_entry_price * (1.0 + adjusted_percent / 100.0)
        stop_price = min(state.stop_loss_price, candidate)
        return TrailingState(updated_entry_price=stop_price, stop_loss_price=stop_price)
    return state


class SustainableTrailingStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 435157."""

    instrument_id: InstrumentId
    bar_type: BarType
    position_type: str = "LONG"
    initial_stop_loss_percent: float = 3.0
    warmup_days: int = 0
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SustainableTrailingStopLossStrategy(Strategy):
    """Maintain an always-on directional position with a recursive close stop.

    Changelog 2026-09-26 (Strategy Refactor V3): the source full-balance entry is
    replaced by the shared managed capital-fraction decision with the Runtime exposure
    snapshot (order_fraction 1.0 of initial capital at leverage 1). Entries wait for no
    pending orders. The source close-based trailing stop remains the loss exit; every
    exit latches reduce-only closes until actually flat with nothing pending. After a
    restart the lost trailing state is rebuilt from the actual average fill
    (``avg_px_open``); a position without a strategy record is closed. ``on_stop``
    cancels orders and closes reduce-only.
    """

    def __init__(self, config: SustainableTrailingStopLossConfig) -> None:
        super().__init__(config)
        if config.position_type not in ("LONG", "SHORT"):
            raise ValueError("position_type must be LONG or SHORT")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.initial_stop_loss_percent < 100.0:
            raise ValueError("initial_stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._trailing_state: TrailingState | None = None
        self._exit_pending = False

    @property
    def _direction(self) -> PositionDirection:
        return "SHORT" if self.config.position_type == "SHORT" else "LONG"

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if (
            bar.bar_type != self.config.bar_type
            or self.instrument is None
            or bar.ts_event < self.config.trade_start_ns
        ):
            return
        close = bar.close.as_double()
        if close <= 0.0:
            return
        current_side = self._current_side()
        target_side = 1 if self._direction == "LONG" else -1
        in_position = current_side != 0
        unprotected = False
        if in_position and not self._exit_pending and self._trailing_state is None:
            # Restart: rebuild the stop from the actual average fill, never hold unprotected.
            entry = self._entry_price()
            if entry is None:
                unprotected = True
            elif current_side == target_side:
                self._trailing_state = initial_trailing_state(
                    entry,
                    float(self.config.initial_stop_loss_percent),
                    self._direction,
                )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            current_side = 0
        if current_side == 0:
            if self._has_pending():
                return
            self._trailing_state = initial_trailing_state(
                close,
                float(self.config.initial_stop_loss_percent),
                self._direction,
            )
            self._submit_entry(target_side, close)
            return
        if current_side != target_side:
            self._trailing_state = None
            self._latch_exit(True)
            return
        if stop_was_crossed(close, self._trailing_state.stop_loss_price, self._direction):
            self._trailing_state = None
            self._latch_exit(True)
            return
        self._trailing_state = advance_trailing_state(
            self._trailing_state,
            close,
            float(self.config.initial_stop_loss_percent),
            self._direction,
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_entry(self, target_side: int, close: float) -> None:
        """Submit the source's directional market entry through managed sizing."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target_side == 1 else OrderSide.SELL,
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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._trailing_state = None
