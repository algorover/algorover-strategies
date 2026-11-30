from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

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
from nautilus_trader.trading.strategy import Strategy


def has_price_drop_signal(open_price: float, low_price: float, percent_drop: float) -> bool:
    """Return the source long signal for one completed bar."""
    if not all(isfinite(value) and value > 0.0 for value in (open_price, low_price)):
        raise ValueError("bar prices must be finite and positive")
    if not isfinite(percent_drop) or percent_drop < -100.0:
        raise ValueError("percent_drop must be finite and at least -100")
    return low_price <= open_price * (1.0 + percent_drop * 0.01)


@dataclass(frozen=True)
class ExitDecision:
    """Describe one completed-bar exit and its active price levels."""

    should_exit: bool
    reason: str | None
    target_price: float
    trailing_stop_price: float


class LongExitState:
    """Track the fixed target and source trailing offset for one long position."""

    def __init__(self, target_profit_percent: float, trailing_stop_percent: float) -> None:
        if not isfinite(target_profit_percent) or target_profit_percent < 0.0:
            raise ValueError("target_profit_percent must be finite and non-negative")
        if not isfinite(trailing_stop_percent) or trailing_stop_percent < 0.0:
            raise ValueError("trailing_stop_percent must be finite and non-negative")
        self.target_fraction = target_profit_percent * 0.01
        self.trailing_fraction = trailing_stop_percent * 0.01
        self.entry_price: float | None = None
        self.peak_price: float | None = None

    def activate(self, entry_price: float) -> None:
        """Start a lifecycle using the actual average entry price."""
        if not isfinite(entry_price) or entry_price <= 0.0:
            raise ValueError("entry_price must be finite and positive")
        self.entry_price = entry_price
        self.peak_price = entry_price

    def update(self, high_price: float, low_price: float) -> ExitDecision:
        """Apply the target and trailing offset to a completed position bar."""
        if self.entry_price is None or self.peak_price is None:
            raise RuntimeError("exit state is not active")
        if not all(isfinite(value) and value > 0.0 for value in (high_price, low_price)):
            raise ValueError("bar prices must be finite and positive")

        self.peak_price = max(self.peak_price, high_price)
        target_price = self.entry_price * (1.0 + self.target_fraction)
        trailing_stop_price = self.peak_price - self.entry_price * self.trailing_fraction

        # A target touch is selected first when both source exits occur in one bar.
        if high_price >= target_price:
            return ExitDecision(True, "target_profit", target_price, trailing_stop_price)
        if low_price <= trailing_stop_price:
            return ExitDecision(True, "trailing_stop", target_price, trailing_stop_price)
        return ExitDecision(False, None, target_price, trailing_stop_price)

    def reset(self) -> None:
        """Clear all prices after the long position closes."""
        self.entry_price = None
        self.peak_price = None


STRATEGY_SLUG = "dynamic-take-profit-smart-trailing"
MIN_TRAILING_STOP_PERCENT = 0.01


class DynamicTakeProfitSmartTrailingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ price-drop long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    percent_drop: float = -0.98
    target_profit_percent: float = 1.23
    trailing_stop_percent: float = 0.6
    warmup_days: int = 0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicTakeProfitSmartTrailing(Strategy):
    """Buy completed-bar price drops and manage the source long-only exits.

    Managed runtime contract: one long position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The trailing offset is measured
    from the actual average fill and starts at the fill (initial stop
    ``avg_px_open * (1 - trailing_stop_percent / 100)``), so it is the loss exit.
    Any exit latches: open orders are canceled and the position is closed
    reduce-only until actually flat with no pending orders; no entry on that path.
    """

    def __init__(self, config: DynamicTakeProfitSmartTrailingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_TRAILING_STOP_PERCENT <= config.trailing_stop_percent < 100.0:
            raise ValueError("trailing_stop_percent must be in [0.01, 100)")
        if config.warmup_days < 0:
            raise ValueError("warmup_days must be non-negative")
        has_price_drop_signal(1.0, 1.0, config.percent_drop)
        self.instrument: Instrument | None = None
        self.exit_state = LongExitState(config.target_profit_percent, config.trailing_stop_percent)
        self._exit_pending = False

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

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if is_long and not self._exit_pending:
            if self.exit_state.entry_price is None:
                entry_price = self._average_entry_price()
                if entry_price is None:
                    # Unknown fill price fails closed through the exit latch.
                    self._exit_pending = True
                else:
                    self.exit_state.activate(entry_price)
            if not self._exit_pending:
                decision = self.exit_state.update(bar.high.as_double(), bar.low.as_double())
                self._exit_pending = decision.should_exit
        if self._exit_pending:
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
                self.exit_state.reset()
            return
        if is_long:
            return

        self.exit_state.reset()
        if self._has_pending_orders():
            return
        if has_price_drop_signal(
            bar.open.as_double(),
            bar.low.as_double(),
            self.config.percent_drop,
        ):
            self._enter_long(bar.close.as_double())

    def on_position_closed(self, event) -> None:
        """Release the exit latch once actually flat with no pending orders."""
        if (
            self._exit_pending
            and self.portfolio.is_flat(self.config.instrument_id)
            and not self._has_pending_orders()
        ):
            self._exit_pending = False
            self.exit_state.reset()

    def _average_entry_price(self) -> float | None:
        """Return the open position average price, or None until it is available."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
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
        self.exit_state.reset()

    def on_reset(self) -> None:
        self.exit_state.reset()
        self._exit_pending = False
