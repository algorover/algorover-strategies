from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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

STRATEGY_SLUG = "double-moving-average-reversal"


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible WMA after a complete source window exists."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def pine_round_positive(value: float) -> int:
    """Round a positive value as used by the Pine v2 length expressions."""
    if value < 0.0:
        raise ValueError("Only positive length values can be rounded")
    return math.floor(value + 0.5)


def decide_action(
    *,
    position: str,
    current_prediction: bool | None,
    delayed_prediction: bool | None,
    fast_hull: float | None,
    delayed_hull: float | None,
    close: float,
    delayed_high: float | None,
    delayed_low: float | None,
) -> str | None:
    """Apply the source's entry-first position lifecycle to completed-bar values."""
    if position == "FLAT":
        if delayed_prediction is True and fast_hull is not None and delayed_hull is not None:
            return "ENTER_LONG" if fast_hull > delayed_hull else None
        if delayed_prediction is False and fast_hull is not None and delayed_hull is not None:
            return "ENTER_SHORT" if delayed_hull > fast_hull else None
        return None
    if position == "SHORT":
        if current_prediction is True and delayed_low is not None and close < delayed_low:
            return "EXIT_SHORT"
        return None
    if position == "LONG":
        if current_prediction is False and delayed_high is not None and close > delayed_high:
            return "EXIT_LONG"
        return None
    raise ValueError(f"Unsupported position state: {position}")


class DoubleMovingAverageSignal:
    """Track the recursive prediction and delayed Hull-MA comparison from FMZ 429473."""

    def __init__(
        self,
        *,
        decision_threshold: float,
        post_signal_delay: int,
        close_delay: int,
        hull_length: int,
    ) -> None:
        if decision_threshold < 0.0:
            raise ValueError("decision_threshold cannot be negative")
        if post_signal_delay < 1:
            raise ValueError("post_signal_delay must be positive")
        if close_delay < 1:
            raise ValueError("close_delay must be positive")
        if hull_length < 1:
            raise ValueError("hull_length must be positive")
        self.decision_threshold = decision_threshold
        self.post_signal_delay = post_signal_delay
        self.close_delay = close_delay
        self.hull_length = hull_length
        self.half_length = max(1, pine_round_positive(hull_length / 2.0))
        self.root_length = max(1, pine_round_positive(math.sqrt(hull_length)))
        capacity = hull_length + self.root_length + close_delay + 4
        self.closes: deque[float] = deque(maxlen=capacity)
        self.highs: deque[float] = deque(maxlen=close_delay + 1)
        self.lows: deque[float] = deque(maxlen=close_delay + 1)
        self.differences: deque[float] = deque(maxlen=self.root_length + 2)
        self.predictions: deque[bool | None] = deque(maxlen=post_signal_delay + 1)
        self.previous_close: float | None = None
        self.current_prediction: bool | None = None

    def update(self, *, close: float, high: float, low: float, position: str) -> str | None:
        """Return one source action for a completed bar, or None during warm-up."""
        prediction = self._update_prediction(close)
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)

        half = weighted_moving_average(list(self.closes), self.half_length)
        full = weighted_moving_average(list(self.closes), self.hull_length)
        if half is not None and full is not None:
            self.differences.append(2.0 * half - full)

        differences = list(self.differences)
        fast_hull = weighted_moving_average(differences, self.root_length)
        delayed_hull = weighted_moving_average(differences[:-2], self.root_length)
        delayed_prediction = (
            self.predictions[-self.post_signal_delay - 1]
            if len(self.predictions) > self.post_signal_delay
            else None
        )
        delayed_high = self.highs[0] if len(self.highs) > self.close_delay else None
        delayed_low = self.lows[0] if len(self.lows) > self.close_delay else None
        return decide_action(
            position=position,
            current_prediction=prediction,
            delayed_prediction=delayed_prediction,
            fast_hull=fast_hull,
            delayed_hull=delayed_hull,
            close=close,
            delayed_high=delayed_high,
            delayed_low=delayed_low,
        )

    def _update_prediction(self, close: float) -> bool | None:
        """Update the daily close-change state, retaining it inside the threshold band."""
        if self.previous_close is not None and self.previous_close != 0.0:
            confidence = (close - self.previous_close) / self.previous_close
            if confidence > self.decision_threshold:
                self.current_prediction = True
            elif confidence < -self.decision_threshold:
                self.current_prediction = False
        self.previous_close = close
        self.predictions.append(self.current_prediction)
        return self.current_prediction


class DoubleMovingAverageReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 429473 daily double moving average reversal configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    decision_threshold: float = 0.001
    post_signal_delay: PositiveInt = 1
    close_delay: PositiveInt = 5
    hull_length: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.078


class DoubleMovingAverageReversal(Strategy):
    """Trade FMZ 429473 on completed daily bars without pyramiding or direct reversal.

    Managed runtime contract: one netting position that opens only when flat
    with no working orders, sized by the shared capital-fraction decision
    against the Runtime exposure snapshot. Source exits and the migration-added
    percent stop (``stop_loss_pct`` from the actual average fill, checked on
    completed bars) close reduce-only; the stop cancels orders and latches until
    actually flat with no pending orders.
    """

    def __init__(self, config: DoubleMovingAverageReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._exit_pending = False

    def _new_signal(self) -> DoubleMovingAverageSignal:
        """Return fresh source state for startup and engine resets."""
        return DoubleMovingAverageSignal(
            decision_threshold=self.config.decision_threshold,
            post_signal_delay=self.config.post_signal_delay,
            close_delay=self.config.close_delay,
            hull_length=self.config.hull_length,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        position = self._position_state()
        action = self.signal.update(
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            position=position,
        )
        if not allow_orders:
            return
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(position == "LONG", position == "SHORT")
            return
        if action is not None and not self._has_pending():
            self._execute(action, bar.close.as_double())

    def _position_state(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    # ------------------------------------------------------------------ events

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    # --------------------------------------------------------------- openings

    def _execute(self, action: str, price: float) -> None:
        """Submit the single entry or reduce-only exit represented by the source action."""
        if action in {"EXIT_LONG", "EXIT_SHORT"}:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action not in {"ENTER_LONG", "ENTER_SHORT"}:
            raise ValueError(f"Unsupported action: {action}")
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if action == "ENTER_LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float) -> Quantity | None:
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

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
