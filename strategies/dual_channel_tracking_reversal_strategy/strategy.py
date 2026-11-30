"""FMZ dual-channel tracking reversal logic and NautilusTrader adapter."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-channel-tracking-reversal-strategy"


Direction = Literal["LONG", "SHORT"]


def linear_regression_last(values: list[float]) -> float:
    """Return the fitted ordinary-least-squares value at the final index."""

    if len(values) < 2 or any(not isfinite(value) for value in values):
        raise ValueError("values must contain at least two finite numbers")
    count = len(values)
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    variance_x = sum((index - mean_x) ** 2 for index in range(count))
    slope = sum(
        (index - mean_x) * (value - mean_y)
        for index, value in enumerate(values)
    ) / variance_x
    return mean_y + slope * ((count - 1) - mean_x)


def signal_direction(*, regression_value: float, ema_roc: float, percent_change: float) -> Direction | None:
    """Map the FMZ movement test and regression sign to a desired direction."""

    moving = ema_roc > percent_change / 2.0 or ema_roc < -percent_change / 2.0
    if not moving:
        return None
    if regression_value > 0.0:
        return "LONG"
    if regression_value < 0.0:
        return "SHORT"
    return None


def exit_levels(
    *,
    direction: Direction,
    entry_price: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return the FMZ percentage stop and take-profit levels."""

    stop_fraction = stop_loss_percent / 100.0
    take_fraction = take_profit_percent / 100.0
    if direction == "LONG":
        return entry_price * (1.0 - stop_fraction), entry_price * (1.0 + take_fraction)
    return entry_price * (1.0 + stop_fraction), entry_price * (1.0 - take_fraction)


def exit_triggered(
    *,
    direction: Direction,
    bar_high: float,
    bar_low: float,
    stop_price: float,
    take_price: float,
) -> bool:
    """Return whether a completed bar touched either FMZ exit level."""

    if direction == "LONG":
        return bar_low <= stop_price or bar_high >= take_price
    return bar_high >= stop_price or bar_low <= take_price


class DualChannelTrackingReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    kc_length: PositiveInt = 22
    kc_multiplier: PositiveFloat = 1.5
    use_true_range: bool = True
    roc_length: PositiveInt = 30
    percent_change: PositiveFloat = 7.0
    stop_loss_percent: PositiveFloat = 100.0
    take_profit_percent: PositiveFloat = 5000.0
    risk_stop_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualChannelState:
    """Completed-bar indicator state reproducing the Pine calculations.

    Bollinger and Keltner values are retained even though the published FMZ
    execution block does not use its squeeze variables when forming entries.
    """

    def __init__(
        self,
        *,
        bb_length: int,
        bb_multiplier: float,
        kc_length: int,
        kc_multiplier: float,
        use_true_range: bool,
        roc_length: int,
        percent_change: float,
    ) -> None:
        self.bb_length = bb_length
        self.bb_multiplier = bb_multiplier
        self.kc_length = kc_length
        self.kc_multiplier = kc_multiplier
        self.use_true_range = use_true_range
        self.roc_length = roc_length
        self.percent_change = percent_change
        history = max(bb_length, kc_length * 2 - 1, roc_length + 1)
        self.closes: deque[float] = deque(maxlen=history)
        self.highs: deque[float] = deque(maxlen=kc_length)
        self.lows: deque[float] = deque(maxlen=kc_length)
        self.ranges: deque[float] = deque(maxlen=kc_length)
        self.deviations: deque[float] = deque(maxlen=kc_length)
        self.regression_value: float | None = None
        self.ema_roc: float | None = None
        self.squeeze_on: bool | None = None
        self.squeeze_off: bool | None = None
        self._previous_close: float | None = None
        self._last_bar_key: object | None = None

    @property
    def ready(self) -> bool:
        """Return whether both entry indicators have values."""

        return self.regression_value is not None and self.ema_roc is not None

    def update(self, *, high: float, low: float, close: float, bar_key: object) -> bool:
        """Accept one unique completed bar and update all source indicators."""

        if bar_key == self._last_bar_key:
            return False
        if not all(isfinite(value) for value in (high, low, close)) or low > high or close <= 0.0:
            raise ValueError("bar prices must be finite, positive, and ordered")

        previous_close = self._previous_close
        raw_range = high - low
        true_range = raw_range
        if previous_close is not None:
            true_range = max(raw_range, abs(high - previous_close), abs(low - previous_close))
        self.closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        self.ranges.append(true_range if self.use_true_range else raw_range)
        self._previous_close = close
        self._last_bar_key = bar_key

        if len(self.highs) == self.kc_length:
            kc_closes = list(self.closes)[-self.kc_length :]
            kc_middle = sum(kc_closes) / self.kc_length
            range_middle = (max(self.highs) + min(self.lows)) / 2.0
            self.deviations.append(close - (range_middle + kc_middle) / 2.0)
            range_average = sum(self.ranges) / self.kc_length
            if len(self.closes) >= self.bb_length:
                bb_closes = list(self.closes)[-self.bb_length :]
                bb_middle = sum(bb_closes) / self.bb_length
                variance = sum((value - bb_middle) ** 2 for value in bb_closes) / self.bb_length
                bb_width = self.bb_multiplier * sqrt(variance)
                kc_width = self.kc_multiplier * range_average
                lower_bb, upper_bb = bb_middle - bb_width, bb_middle + bb_width
                lower_kc, upper_kc = kc_middle - kc_width, kc_middle + kc_width
                self.squeeze_on = lower_bb > lower_kc and upper_bb < upper_kc
                self.squeeze_off = lower_bb < lower_kc and upper_bb > upper_kc

        if len(self.deviations) == self.kc_length:
            self.regression_value = linear_regression_last(list(self.deviations))

        if len(self.closes) >= self.roc_length + 1:
            reference = list(self.closes)[-(self.roc_length + 1)]
            roc = 100.0 * (close - reference) / reference
            ema_period = self.roc_length / 2.0
            alpha = 2.0 / (ema_period + 1.0)
            if self.ema_roc is None:
                self.ema_roc = roc
            else:
                self.ema_roc += alpha * (roc - self.ema_roc)
        return True

    def direction(self) -> Direction | None:
        """Return the current FMZ desired direction."""

        if not self.ready:
            return None
        assert self.regression_value is not None
        assert self.ema_roc is not None
        return signal_direction(
            regression_value=self.regression_value,
            ema_roc=self.ema_roc,
            percent_change=self.percent_change,
        )

    def reset(self) -> None:
        """Clear all indicator history."""

        self.__init__(
            bb_length=self.bb_length,
            bb_multiplier=self.bb_multiplier,
            kc_length=self.kc_length,
            kc_multiplier=self.kc_multiplier,
            use_true_range=self.use_true_range,
            roc_length=self.roc_length,
            percent_change=self.percent_change,
        )


class DualChannelTrackingReversal(Strategy):
    """Trade the source strategy on completed hourly bars.

    Strategy Refactor V3 (2026-09-25): openings are sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot, replacing the source's
    full-balance quantity with ``order_fraction`` 1.0 of ``initial_capital`` x ``leverage``.
    Reversals keep the existing close-first flow: the opposite position is closed
    reduce-only and a new side opens on a later bar only once flat with no pending orders.
    The source percentage stop/take-profit (anchored to the entry fill) is kept; the added
    ``risk_stop_pct`` loss exit (not in the source, whose default 100 percent stop is never
    reached) closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.
    """

    def __init__(self, config: DualChannelTrackingReversalConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._state = DualChannelState(
            bb_length=config.bb_length,
            bb_multiplier=config.bb_multiplier,
            kc_length=config.kc_length,
            kc_multiplier=config.kc_multiplier,
            use_true_range=config.use_true_range,
            roc_length=config.roc_length,
            percent_change=config.percent_change,
        )
        self._entry_order_id = None
        self._entry_side: OrderSide | None = None
        self._entry_price: float | None = None
        self._pending_direction: Direction | None = None

    def _validate_config(self) -> None:
        numeric_fields = (
            "bb_length",
            "bb_multiplier",
            "kc_length",
            "kc_multiplier",
            "roc_length",
            "percent_change",
            "stop_loss_percent",
            "take_profit_percent",
            "warmup_days",
        )
        for field in numeric_fields:
            value = getattr(self.config, field)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        required_bars = max(
            self.config.kc_length * 2 - 1,
            self.config.roc_length + 1,
            self.config.bb_length,
        )
        required = self.config.bar_type.spec.timedelta * required_bars
        if timedelta(days=self.config.warmup_days) < required:
            raise ValueError(f"warmup_days must cover at least {required}")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= self.config.risk_stop_pct < 100.0:
            raise ValueError("risk_stop_pct must be at least 0.1 and below 100")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if not self._update_state(bar) or not self._state.ready:
            return
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            self._pending_direction = None
            return
        if self._has_pending():
            return

        position = self._position_direction()
        if position is not None and self._entry_price is not None:
            stop_price, take_price = exit_levels(
                direction=position,
                entry_price=self._entry_price,
                stop_loss_percent=self.config.stop_loss_percent,
                take_profit_percent=self.config.take_profit_percent,
            )
            if exit_triggered(
                direction=position,
                bar_high=bar.high.as_double(),
                bar_low=bar.low.as_double(),
                stop_price=stop_price,
                take_price=take_price,
            ):
                self._pending_direction = None
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        desired = self._state.direction()
        if position is None:
            direction = desired or self._pending_direction
            self._pending_direction = None
            if direction is not None:
                self._enter(direction, bar.close.as_double())
        elif desired is not None and desired != position:
            self._pending_direction = desired
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _position_direction(self) -> Direction | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _update_state(self, bar: Bar) -> bool:
        return self._state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            bar_key=bar.ts_event,
        )

    def _enter(self, direction: Direction, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self._entry_side = side
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if event.client_order_id == self._entry_order_id and event.order_side == self._entry_side:
            self._entry_price = event.last_px.as_double()

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.risk_stop_pct)
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._state.reset()
        self.instrument = None
        self._entry_order_id = None
        self._entry_side = None
        self._entry_price = None
        self._pending_direction = None
