from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "price-momentum-tracking-stop-loss"


@dataclass(frozen=True)
class MomentumSignal:
    """Return the completed-bar momentum values and entry direction."""

    momentum: float
    momentum_change: float
    direction: int


class MomentumState:
    """Calculate the source momentum and its one-bar change."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._previous_momentum: float | None = None

    @property
    def initialized(self) -> bool:
        """Return whether current and previous momentum values are available."""
        return len(self._closes) == self._closes.maxlen

    def update(self, close: float) -> MomentumSignal | None:
        """Consume one close and return the source signal when fully warmed."""
        if not isfinite(close) or close <= 0.0:
            raise ValueError("close must be finite and positive")
        self._closes.append(close)
        if len(self._closes) <= self.length:
            return None

        values = list(self._closes)
        momentum = values[-1] - values[-1 - self.length]
        if self._previous_momentum is None:
            self._previous_momentum = momentum
            return None
        momentum_change = momentum - self._previous_momentum
        self._previous_momentum = momentum
        direction = 1 if momentum > 0.0 and momentum_change > 0.0 else -1 if momentum < 0.0 and momentum_change < 0.0 else 0
        return MomentumSignal(momentum, momentum_change, direction)

    def reset(self) -> None:
        """Clear all rolling momentum state."""
        self._closes.clear()
        self._previous_momentum = None


class TrailingStopState:
    """Track activation and the best intrabar extreme for either side."""

    def __init__(self, activation_pct: float, distance_pct: float) -> None:
        for name, value in (("activation_pct", activation_pct), ("distance_pct", distance_pct)):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.activation_fraction = activation_pct * 0.01
        self.distance_fraction = distance_pct * 0.01
        self.extreme: float | None = None

    @property
    def enabled(self) -> bool:
        """Match Pine's conversion of a zero trailing distance to na."""
        return self.distance_fraction > 0.0

    def update(self, side: int, entry_price: float, high: float, low: float) -> bool:
        """Update the extreme and return whether the completed bar trips the trail."""
        if side not in (-1, 1):
            raise ValueError("side must be -1 or 1")
        if not self.enabled:
            return False
        if side > 0:
            active = self.extreme is not None or self.activation_fraction == 0.0 or high > entry_price * (1.0 + self.activation_fraction)
            if active:
                self.extreme = high if self.extreme is None else max(self.extreme, high)
            return self.extreme is not None and low < self.extreme * (1.0 - self.distance_fraction)
        active = self.extreme is not None or self.activation_fraction == 0.0 or low < entry_price * (1.0 - self.activation_fraction)
        if active:
            self.extreme = low if self.extreme is None else min(self.extreme, low)
        return self.extreme is not None and high > self.extreme * (1.0 + self.distance_fraction)

    def reset(self) -> None:
        """Clear the tracked extreme after a position closes or reverses."""
        self.extreme = None


def make_positive_quantity(instrument: Instrument, raw_quantity: float) -> Quantity | None:
    """Round a requested quantity and reject values that collapse to zero."""
    try:
        quantity = instrument.make_qty(raw_quantity, True)
    except ValueError:
        return None
    return quantity if quantity.as_double() > 0.0 else None


class PriceMomentumTrackingStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ price-momentum tracking-stop migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 12
    trailing_activation_pct: float = 0.0
    trailing_stop_pct: float = 0.0
    warmup_days: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class PriceMomentumTrackingStopLoss(Strategy):
    """Place bidirectional stop entries and manage the source trailing exit.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The resting stop entry is an opening order
    and is sized at its trigger price; the source cancels and re-places it every bar,
    so a replacement entry is submitted only after the previous entry order is
    confirmed cancelled (it is reserved exposure until then). An opposite signal while
    in a position places a reduce-only stop for the actual position at the source
    trigger instead of one order of target plus position; the new side opens with a
    managed market entry only after the position is closed and nothing is pending.
    The source trailing exit is kept (disabled in the preset); ``stop_loss_pct`` closes
    when a completed bar breaches that distance from the actual average entry (also
    after a restart); a net position without a strategy position record is closed.
    Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PriceMomentumTrackingStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for name, value in (
            ("trailing_activation_pct", config.trailing_activation_pct),
            ("trailing_stop_pct", config.trailing_stop_pct),
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        required = config.bar_type.spec.timedelta * (config.length + 2)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.momentum_state = MomentumState(config.length)
        self.trailing_state = TrailingStopState(config.trailing_activation_pct, config.trailing_stop_pct)
        self.entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._queued_stop_entry: tuple[int, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start, None, 0, None, None)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self.momentum_state.update(data.close.as_double())

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.entry_price = event.last_px.as_double()
        self.trailing_state.reset()

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # Deferred entries belong to the bar that produced them only.
        self._deferred_entry = None
        self._queued_stop_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                self.momentum_state.update(close)
                return
            is_long = is_short = False
        side = 1 if is_long else -1 if is_short else 0

        if side == 0:
            self.entry_price = None
            self.trailing_state.reset()
        elif self.entry_price is not None and self.trailing_state.update(side, self.entry_price, high, low):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.trailing_state.reset()
            self.momentum_state.update(close)
            return

        signal = self.momentum_state.update(close)
        replacing = self._has_pending()
        self.cancel_all_orders(self.config.instrument_id)
        if signal is None or signal.direction == 0 or signal.direction == side:
            return
        tick = self.instrument.price_increment.as_double()
        trigger = high + tick if signal.direction > 0 else low - tick
        if side != 0:
            self._submit_reversal_stop(signal.direction, trigger)
        elif replacing:
            # The previous entry stays reserved until its cancel is confirmed.
            self._queued_stop_entry = (signal.direction, trigger)
        else:
            self._submit_entry(signal.direction, trigger)

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._queued_stop_entry is None:
            return
        if self._exit_pending or self._has_pending() or not self._is_flat():
            return
        direction, trigger = self._queued_stop_entry
        self._queued_stop_entry = None
        self._submit_entry(direction, trigger)

    def _submit_entry(self, direction: int, trigger: float) -> bool:
        quantity = self._entry_quantity(trigger)
        if quantity is None:
            return False
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
            trigger_price=self.instrument.make_price(trigger),  # type: ignore[union-attr]
        )
        self.submit_order(order)
        return True

    def _submit_reversal_stop(self, direction: int, trigger: float) -> None:
        """Close the actual position at the source trigger; open only once flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=positions[0].quantity,
            trigger_price=self.instrument.make_price(trigger),  # type: ignore[union-attr]
            reduce_only=True,
        )
        self._deferred_entry = (side, trigger)
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._queued_stop_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _entry_quantity(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._queued_stop_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.momentum_state.reset()
        self.trailing_state.reset()

    def on_reset(self) -> None:
        self.entry_price = None
        self.momentum_state.reset()
        self.trailing_state.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._queued_stop_entry = None
