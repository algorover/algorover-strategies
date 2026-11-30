from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-oscillator-trend-following"


@dataclass(frozen=True)
class OscillatorState:
    """Hold the recursive EMA and rolling oscillator window for one bar."""

    ema: float
    deviations: tuple[float, ...]
    value: float
    limit: float | None


@dataclass(frozen=True)
class OscillatorUpdate:
    """Return the next source state and the two source trading signals."""

    state: OscillatorState
    enter_long: bool
    exit_long: bool


def update_oscillator(
    *,
    close: float,
    ema_length: int,
    factor: float,
    enter_oversold: bool,
    previous: OscillatorState | None,
) -> OscillatorUpdate:
    """Evaluate the Pine EMA oscillator, population deviation, and crosses."""
    alpha = 2.0 / (ema_length + 1.0)
    ema = close if previous is None else alpha * close + (1.0 - alpha) * previous.ema
    value = close - ema
    prior_values = () if previous is None else previous.deviations
    deviations = (prior_values + (value,))[-ema_length:]

    limit = None
    if len(deviations) == ema_length:
        mean = sum(deviations) / ema_length
        variance = sum((item - mean) ** 2 for item in deviations) / ema_length
        direction = -1.0 if enter_oversold else 1.0
        limit = direction * sqrt(variance) * factor

    enter_long = False
    if previous is not None and previous.limit is not None and limit is not None:
        if enter_oversold:
            enter_long = previous.value >= previous.limit and value < limit
        else:
            enter_long = previous.value <= previous.limit and value > limit

    exit_long = False
    if previous is not None:
        exit_long = (previous.value <= 0.0 and value > 0.0) or (
            previous.value >= 0.0 and value < 0.0
        )

    return OscillatorUpdate(
        state=OscillatorState(
            ema=ema,
            deviations=deviations,
            value=value,
            limit=limit,
        ),
        enter_long=enter_long,
        exit_long=exit_long,
    )


class EmaOscillatorTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the representable defaults of FMZ strategy 431217."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    factor: PositiveFloat = 1.7
    enter_oversold: bool = True
    max_entries: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    # Per-leg fraction: legacy allocation_pct 30 percent of account balance per entry.
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaOscillatorTrendFollowing(Strategy):
    """Trade long-only one-hour EMA oscillator crosses with limited pyramiding.

    V3 topology: cross-event pyramid in one long netting position. Every entry leg is
    one market order sized by the shared managed capital-fraction decision
    (``initial_capital x leverage x order_fraction``) against a fresh Runtime snapshot
    of current equity, the filled position and reserved opening orders. Only one leg
    can be submitted per bar and no decision is taken while any order is live, so
    there are no same-event legs. Legs held are derived from the actual position
    (distinct buy orders, or cost basis in leg budgets after a restart) and bounded by
    ``max_entries`` with the static invariant
    ``order_fraction x max_entries <= max_total_exposure_fraction <= 1``. The source
    zero-axis exit closes the actual position reduce-only. Migration-added loss exit:
    ``stop_loss_pct`` below the actual average fill, checked on completed bars; it
    cancels open orders and latches reduce-only closes until actually flat with no
    pending orders. It depends only on ``avg_px_open``, so it also protects a position
    found after a restart.
    """

    def __init__(self, config: EmaOscillatorTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state: OscillatorState | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        update = self._update_state(bar)
        position = self._position()
        if self._exit_pending or (position is not None and self._stop_hit(bar.low.as_double())):
            self._latch_exit(position is not None)
            return
        if self._has_pending_orders():
            return

        if update.exit_long and position is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if update.enter_long and self._open_legs() < int(self.config.max_entries):
            self._submit_entry(bar.close.as_double())

    def _update_state(self, bar: Bar) -> OscillatorUpdate:
        """Advance the source calculation using a completed signal bar."""
        update = update_oscillator(
            close=bar.close.as_double(),
            ema_length=int(self.config.ema_length),
            factor=float(self.config.factor),
            enter_oversold=self.config.enter_oversold,
            previous=self._state,
        )
        self._state = update.state
        return update

    # ------------------------------------------------------------ position state

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _leg_budget(self) -> float:
        c = self.config
        return float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)

    def _open_legs(self) -> int:
        """Legs held: distinct buy orders in the position, or cost basis after a restart."""
        position = self._position()
        if position is None:
            return 0
        assert self.instrument is not None
        buys = {
            str(event.client_order_id)
            for event in getattr(position, "events", ())
            if event.order_side == OrderSide.BUY
        }
        cost = (
            position.quantity.as_double() * float(position.avg_px_open)
            * float(self.instrument.multiplier)
        )
        return max(len(buys), int(cost / self._leg_budget() + 0.5))

    # --------------------------------------------------------------- risk exit

    def _stop_hit(self, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        position = self._position()
        if position is None:
            return False
        average = float(position.avg_px_open)
        if average <= 0.0:
            return True
        return low * 100.0 <= average * (100.0 - float(self.config.stop_loss_pct))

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

    # ---------------------------------------------------------------- openings

    def _submit_entry(self, close: float) -> None:
        """Submit one managed pyramid leg at the signal close."""
        quantity = self._entry_quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _entry_quantity(self, price: float) -> Quantity | None:
        """Size one leg from the Runtime snapshot; never assume flat or read balance."""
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state = None
        self._exit_pending = False
