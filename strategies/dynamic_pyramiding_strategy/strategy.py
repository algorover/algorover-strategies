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
from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-pyramiding-strategy"


@dataclass(frozen=True)
class PyramidingAction:
    """A bar-close instruction with a quote-denominated entry amount."""

    kind: str
    quote_amount: float = 0.0


def decide_pyramiding_action(
    *,
    close: float,
    position_quantity: float,
    position_average_price: float,
    initial_order_price: float,
    current_safety_order: int,
    price_deviation_pct: float,
    take_profit_pct: float,
    base_order_quote: float,
    safety_order_quote: float,
    safety_order_volume_scale: float,
    safety_order_step_scale: float,
    max_safety_orders: int,
) -> PyramidingAction | None:
    """Return the single action selected by the FMZ bar-close rules.

    Safety-order size is deliberately constant. The source multiplies the
    configured safety amount by the volume scale once, rather than raising the
    scale to the safety-order index.
    """
    if close <= 0.0:
        return None
    if position_quantity <= 0.0:
        return PyramidingAction("open", base_order_quote)

    if position_average_price > 0.0:
        take_profit_level = position_average_price * (1.0 + take_profit_pct / 100.0)
        if close >= take_profit_level:
            return PyramidingAction("close")

    safety_trigger = initial_order_price * (
        1.0
        - (price_deviation_pct / 100.0)
        * current_safety_order
        * safety_order_step_scale
    )
    if (
        current_safety_order > 0
        and current_safety_order <= max_safety_orders
        and close < safety_trigger
    ):
        return PyramidingAction(
            "safety",
            safety_order_quote * safety_order_volume_scale,
        )
    return None


class DynamicPyramidingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the signal inputs of FMZ strategy 436245.

    The source cash amounts become managed fractions of ``initial_capital x leverage``:
    ``order_fraction`` for the base order and ``safety_order_fraction`` (times the
    constant ``safety_order_volume_scale``) for every safety order.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    price_deviation_pct: NonNegativeFloat = 2.0
    take_profit_pct: NonNegativeFloat = 1.5
    safety_order_fraction: PositiveFloat = 0.0002
    safety_order_volume_scale: PositiveFloat = 2.0
    safety_order_step_scale: PositiveFloat = 1.0
    max_safety_orders: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: int = 0
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.125


def static_leg_exposure(config: DynamicPyramidingConfig) -> float:
    """Return the base plus all safety legs as a fraction of initial_capital x leverage."""
    return float(config.order_fraction) + int(config.max_safety_orders) * float(
        config.safety_order_fraction,
    ) * float(config.safety_order_volume_scale)


class DynamicPyramidingStrategy(Strategy):
    """Open long, average down at fixed steps, and exit at average-cost profit.

    Strategy Refactor V3: the base order and each constant-size safety order are
    separate legs, one per completed bar, each sized through the shared managed
    decision with the Runtime snapshot (current equity, filled gross and reserved
    opening orders). Safety legs use a bounded ``strategy_size_multiplier`` of
    ``safety_order_fraction x safety_order_volume_scale / order_fraction``; the static
    invariant ``order_fraction + max_safety_orders x safety_order_fraction x
    safety_order_volume_scale <= max_total_exposure_fraction <= 1`` bounds all legs. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage below the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed per-leg sizing, stop_loss_pct
    loss exit, pending-order guard and exit latch.
    """

    def __init__(self, config: DynamicPyramidingConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.safety_order_fraction * config.safety_order_volume_scale > config.order_fraction:
            raise ValueError("a safety leg must not exceed the base order_fraction")
        if static_leg_exposure(config) > config.max_total_exposure_fraction:
            raise ValueError("base plus maximum safety legs exceed exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        self._initial_order_price = 0.0
        self._current_safety_order = 1
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        position = self._open_long_position()
        in_position = position is not None or self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(position, bar.low.as_double())):
            if self._latch_exit(in_position):
                return
            position = None
        if self._has_pending():
            return

        position_quantity = 0.0
        position_average_price = 0.0
        if position is not None:
            position_quantity = position.quantity.as_double() * float(
                self.instrument.multiplier,
            )
            position_average_price = float(position.avg_px_open)

        budget = self._budget_notional()
        action = decide_pyramiding_action(
            close=close,
            position_quantity=position_quantity,
            position_average_price=position_average_price,
            initial_order_price=self._initial_order_price,
            current_safety_order=self._current_safety_order,
            price_deviation_pct=self.config.price_deviation_pct,
            take_profit_pct=self.config.take_profit_pct,
            base_order_quote=budget,
            safety_order_quote=float(self.config.initial_capital) * float(self.config.leverage)
            * float(self.config.safety_order_fraction),
            safety_order_volume_scale=self.config.safety_order_volume_scale,
            safety_order_step_scale=self.config.safety_order_step_scale,
            max_safety_orders=self.config.max_safety_orders,
        )
        if action is None:
            return
        if action.kind == "close":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action.kind == "open":
            self._initial_order_price = close
            self._current_safety_order = 1
        elif action.kind == "safety":
            # As in the source, a safety index is consumed even when no order results.
            self._current_safety_order += 1
        quantity = self._quantity(close, size_multiplier=action.quote_amount / budget)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _budget_notional(self) -> float:
        c = self.config
        return float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)

    def _open_long_position(self):
        """Return the first open long position owned by this strategy, if any."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            if position.is_long:
                return position
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_hit(self, position, low: float) -> bool:
        """Return whether a completed bar low breaches the stop from the actual average fill."""
        if position is None:
            # Net long without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _quantity(self, price: float, size_multiplier: float = 1.0):
        """Size one leg from the Runtime snapshot; filled legs and reservations count."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=min(1.0, float(size_multiplier)),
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
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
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
                "strategy_size_multiplier": min(1.0, float(size_multiplier)),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._initial_order_price = 0.0
        self._current_safety_order = 1
        self._exit_pending = False
