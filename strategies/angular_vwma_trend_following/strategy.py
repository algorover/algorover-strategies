from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import atan
from math import degrees
from math import isfinite

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class SignalSnapshot:
    """Return the completed-bar signal and its source crossover state."""

    entry: str | None
    crossed_over: bool
    crossed_under: bool
    angle_degrees: float | None


class EmaState:
    """Calculate a Pine-compatible EMA seeded by the first source value."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        self.length = length
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the current EMA when initialized."""
        if not isfinite(value):
            raise ValueError("EMA input must be finite")
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class VwmaState:
    """Calculate a rolling volume-weighted moving average."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        self.length = length
        self._prices: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)

    def update(self, price: float, volume: float) -> float | None:
        """Consume a price-volume pair and return the full-window VWMA."""
        if not isfinite(price) or not isfinite(volume) or volume < 0.0:
            raise ValueError("VWMA inputs must be finite and volume must be non-negative")
        self._prices.append(price)
        self._volumes.append(volume)
        if len(self._prices) < self.length:
            return None
        volume_sum = sum(self._volumes)
        if volume_sum == 0.0:
            return None
        return sum(price_value * volume_value for price_value, volume_value in zip(self._prices, self._volumes)) / volume_sum


class AngularVwmaSignalState:
    """Reproduce the source VWMA crossovers, EMA gates, and angle checks."""

    def __init__(self, ma_length: int, angle_period: int, use_bias: bool) -> None:
        if ma_length < 2:
            raise ValueError("ma_length must be at least 2")
        if angle_period < 1:
            raise ValueError("angle_period must be positive")
        self.ma_length = ma_length
        self.angle_period = angle_period
        self.use_bias = use_bias
        self._main_vwma = VwmaState(ma_length)
        self._fast_vwma = VwmaState(8)
        self._high_ema = EmaState(50)
        self._low_ema = EmaState(50)
        self._close_ema = EmaState(50)
        self._bias_ema = EmaState(200)
        self._close_ema_history: deque[float] = deque(maxlen=angle_period + 1)
        self._previous_main: float | None = None
        self._previous_fast: float | None = None

    def update(self, *, high: float, low: float, close: float, volume: float) -> SignalSnapshot:
        """Consume one completed bar and return entry and crossover details."""
        if not all(isfinite(value) for value in (high, low, close, volume)) or high < low or volume < 0.0:
            raise ValueError("bar values must be finite and internally consistent")

        main = self._main_vwma.update(close, volume)
        fast = self._fast_vwma.update(close, volume)
        high_ema = self._high_ema.update(high)
        low_ema = self._low_ema.update(low)
        close_ema = self._close_ema.update(close)
        bias = self._bias_ema.update(close)
        angle = None
        if close_ema is not None:
            self._close_ema_history.append(close_ema)
            if len(self._close_ema_history) > self.angle_period:
                slope = (close_ema - self._close_ema_history[0]) / self.angle_period
                angle = degrees(atan(slope))

        crossed_over = (
            main is not None
            and fast is not None
            and self._previous_main is not None
            and self._previous_fast is not None
            and fast > main
            and self._previous_fast <= self._previous_main
        )
        crossed_under = (
            main is not None
            and fast is not None
            and self._previous_main is not None
            and self._previous_fast is not None
            and fast < main
            and self._previous_fast >= self._previous_main
        )

        entry = None
        long_bias = not self.use_bias or (bias is not None and close > bias)
        short_bias = not self.use_bias or (bias is not None and close < bias)
        if (
            crossed_over
            and angle is not None
            and main is not None
            and high_ema is not None
            and close > main
            and close > high_ema
            and long_bias
            and angle >= 45.0
        ):
            entry = "LONG"
        elif (
            crossed_under
            and angle is not None
            and main is not None
            and low_ema is not None
            and close < main
            and close < low_ema
            and short_bias
            and angle <= 45.0
        ):
            entry = "SHORT"

        if main is not None and fast is not None:
            self._previous_main = main
            self._previous_fast = fast
        return SignalSnapshot(entry, crossed_over, crossed_under, angle)


class CloseBasedStopState:
    """Track the source stop price recalculated from each completed close."""

    def __init__(self, trailing_percent: float) -> None:
        if trailing_percent < 0.1:
            raise ValueError("trailing_percent must be at least 0.1")
        self.fraction = trailing_percent * 0.01
        self.direction: str | None = None
        self.stop_price: float | None = None

    def replace(self, direction: str, close: float) -> float:
        """Replace the active stop and return its new absolute price."""
        if direction not in {"LONG", "SHORT"}:
            raise ValueError("direction must be LONG or SHORT")
        self.direction = direction
        multiplier = 1.0 - self.fraction if direction == "LONG" else 1.0 + self.fraction
        self.stop_price = close * multiplier
        return self.stop_price

    def triggered(self, *, high: float, low: float) -> bool:
        """Return whether a bar crossed the stop active before that bar closed."""
        if self.direction == "LONG" and self.stop_price is not None:
            return low <= self.stop_price
        if self.direction == "SHORT" and self.stop_price is not None:
            return high >= self.stop_price
        return False

    def reset(self) -> None:
        """Clear all stop state after a position closes."""
        self.direction = None
        self.stop_price = None


def position_action(snapshot: SignalSnapshot, *, is_long: bool, is_short: bool) -> str | None:
    """Map source conditions to flat entries or exits from an existing position."""
    if is_long and snapshot.crossed_under:
        return "EXIT"
    if is_short and snapshot.crossed_over:
        return "EXIT"
    if not is_long and not is_short and snapshot.entry == "LONG":
        return "ENTER_LONG"
    if not is_long and not is_short and snapshot.entry == "SHORT":
        return "ENTER_SHORT"
    return None


class AngularVwmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ angular VWMA strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 25
    use_bias: bool = False
    use_trailing: bool = True
    trailing_percent: PositiveFloat = 1.0
    angle_period: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 17


class AngularVwmaTrendFollowing(Strategy):
    """Trade source VWMA crosses and maintain its close-based protective stop."""

    def __init__(self, config: AngularVwmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.ma_length < 2:
            raise ValueError("ma_length must be at least 2")
        if config.trailing_percent < 0.1:
            raise ValueError("trailing_percent must be at least 0.1")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be less than or equal to 1")
        required_bars = max(200, 50 + config.angle_period)
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signal_state = AngularVwmaSignalState(config.ma_length, config.angle_period, config.use_bias)
        self.stop_state = CloseBasedStopState(float(config.trailing_percent))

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self.config.use_trailing and self.stop_state.triggered(high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.stop_state.reset()
            self._update_signal(bar)
            return

        snapshot = self._update_signal(bar)
        if not self._has_pending_orders():
            action = position_action(snapshot, is_long=is_long, is_short=is_short)
            if action == "EXIT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self.stop_state.reset()
                return
            if action == "ENTER_LONG":
                self._enter(OrderSide.BUY, close)
                return
            if action == "ENTER_SHORT":
                self._enter(OrderSide.SELL, close)
                return

        if self.config.use_trailing:
            if is_long:
                self.stop_state.replace("LONG", close)
            elif is_short:
                self.stop_state.replace("SHORT", close)
            else:
                self.stop_state.reset()

    def _update_signal(self, bar: Bar) -> SignalSnapshot:
        return self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="angular_vwma_trend_following", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="angular_vwma_trend_following", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _position_quantity(self, price: float):
        """Return an instrument-rounded quantity or ``None`` when unavailable."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        currency = self.instrument.settlement_currency
        balance = account.balance_free(currency) or account.balance_total(currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {currency}")
            return None
        raw_quantity = balance.as_double() * float(self.config.order_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.stop_state.reset()

    def on_reset(self) -> None:
        self.signal_state = AngularVwmaSignalState(
            self.config.ma_length,
            self.config.angle_period,
            self.config.use_bias,
        )
        self.stop_state.reset()
