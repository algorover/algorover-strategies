from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Track an EMA seeded by its first non-missing source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Return the current EMA while preserving missing upstream values."""
        if value is None:
            return None
        if self.value is None:
            self.value = value
            return value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class T3State:
    """Track the source six-stage EMA cascade and T3 coefficients."""

    def __init__(self, period: int, factor: float) -> None:
        self.factor = factor
        self._emas = [PineEma(period) for _ in range(6)]

    def update(self, close: float) -> float:
        """Return the T3 value after updating all six EMA stages."""
        values: list[float] = []
        current = close
        for ema in self._emas:
            next_value = ema.update(current)
            assert next_value is not None
            current = next_value
            values.append(current)

        factor = self.factor
        c1 = -(factor**3)
        c2 = 3.0 * factor**2 + 3.0 * factor**3
        c3 = -6.0 * factor**2 - 3.0 * factor - 3.0 * factor**3
        c4 = 1.0 + 3.0 * factor + factor**3 + 3.0 * factor**2
        return c1 * values[5] + c2 * values[4] + c3 * values[3] + c4 * values[2]

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


@dataclass(frozen=True)
class SignalState:
    """Represent the two source entry signals for one completed bar."""

    long_entry: bool
    short_entry: bool


@dataclass(frozen=True)
class ExitLevels:
    """Represent the stop and limit prices active on the following bar."""

    stop: float
    target: float


class LemonTdfiState:
    """Track the Lemon channel, TDFI pair, and strict cross state."""

    def __init__(self, lookback_period: int, tdfi_length: int) -> None:
        self.lookback_period = lookback_period
        self.highs: deque[float] = deque(maxlen=lookback_period)
        self.lows: deque[float] = deque(maxlen=lookback_period)
        self.ranges: deque[float] = deque(maxlen=lookback_period)
        self.tdfi = PineEma(tdfi_length)
        self.tdfi_signal = PineEma(9)
        self.previous_close: float | None = None
        self.previous_upper_trigger: float | None = None
        self.previous_lower_trigger: float | None = None

    def update(self, high: float, low: float, close: float, t3: float) -> SignalState:
        """Return source-faithful crossover signals after updating the state."""
        previous_close = self.previous_close
        delta = None if previous_close is None else close - previous_close
        tdfi = self.tdfi.update(delta)
        tdfi_signal = self.tdfi_signal.update(tdfi)

        self.highs.append(high)
        self.lows.append(low)
        self.ranges.append(high - low)
        ready = len(self.ranges) == self.lookback_period
        upper_trigger = None
        lower_trigger = None
        if ready:
            normalized_range = sum(self.ranges) / self.lookback_period
            upper_trigger = max(self.highs) - normalized_range
            lower_trigger = min(self.lows) + normalized_range

        buy_cross = (
            upper_trigger is not None
            and self.previous_upper_trigger is not None
            and previous_close is not None
            and close > upper_trigger
            and previous_close <= self.previous_upper_trigger
        )
        sell_cross = (
            lower_trigger is not None
            and self.previous_lower_trigger is not None
            and previous_close is not None
            and close < lower_trigger
            and previous_close >= self.previous_lower_trigger
        )
        signal_ready = tdfi is not None and tdfi_signal is not None
        signal = SignalState(
            long_entry=signal_ready and buy_cross and tdfi > tdfi_signal and close > t3,
            short_entry=signal_ready and sell_cross and tdfi < tdfi_signal and close < t3,
        )
        self.previous_close = close
        self.previous_upper_trigger = upper_trigger
        self.previous_lower_trigger = lower_trigger
        return signal

    def fixed_stops(self) -> tuple[float, float] | None:
        """Return current long and short fixed stops once the window is full."""
        if len(self.lows) != self.lookback_period:
            return None
        return min(self.lows), max(self.highs)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.ranges.clear()
        self.tdfi.reset()
        self.tdfi_signal.reset()
        self.previous_close = None
        self.previous_upper_trigger = None
        self.previous_lower_trigger = None


def update_trailing_stop(
    *,
    is_long: bool,
    average_entry: float,
    favorable_extreme: float,
    current_stop: float | None,
    activation_percent: float,
    trailing_percent: float,
) -> float | None:
    """Return the ratcheted trailing stop, or preserve an inactive stop."""
    if is_long:
        threshold = average_entry * (1.0 + activation_percent / 100.0)
        if favorable_extreme <= threshold:
            return current_stop
        candidate = favorable_extreme * (1.0 - trailing_percent / 100.0)
        return candidate if current_stop is None else max(current_stop, candidate)

    threshold = average_entry * (1.0 - activation_percent / 100.0)
    if favorable_extreme >= threshold:
        return current_stop
    candidate = favorable_extreme * (1.0 + trailing_percent / 100.0)
    return candidate if current_stop is None else min(current_stop, candidate)


def build_exit_levels(
    *,
    is_long: bool,
    average_entry: float,
    fixed_stop: float,
    trailing_stop: float | None,
    fixed_risk_reward: float,
) -> ExitLevels:
    """Return the combined stop and fixed-risk-reward target from the source."""
    if is_long:
        stop = fixed_stop if trailing_stop is None else max(fixed_stop, trailing_stop)
        target = average_entry + (average_entry - fixed_stop) * fixed_risk_reward
    else:
        stop = fixed_stop if trailing_stop is None else min(fixed_stop, trailing_stop)
        target = average_entry - (fixed_stop - average_entry) * fixed_risk_reward
    return ExitLevels(stop=stop, target=target)


def exit_triggered(
    *,
    is_long: bool,
    open_price: float,
    high: float,
    low: float,
    levels: ExitLevels,
) -> bool:
    """Return whether either previously active protective order traded in the bar."""
    if is_long:
        return open_price <= levels.stop or open_price >= levels.target or low <= levels.stop or high >= levels.target
    return open_price >= levels.stop or open_price <= levels.target or high >= levels.stop or low <= levels.target


class T3MovingAverageTrendFollowingConfig(StrategyConfig, frozen=True):
    """Configuration for FMZ strategy 473237."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 14
    t3_length: PositiveInt = 200
    t3_factor: float = 0.7
    trailing_stop_percent: PositiveFloat = 1.5
    trailing_stop_activation_percent: PositiveFloat = 1.0
    tdfi_length: PositiveInt = 14
    fixed_risk_reward: PositiveFloat = 1.8
    partial_exit_percent: float = 50.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1200


class T3MovingAverageTrendFollowing(Strategy):
    """Trade Lemon channel crosses confirmed by TDFI and the T3 average.

    Exit levels calculated from a completed bar become active for the next bar.
    The source divides its partial-exit input by 100 before passing it to a
    percentage field, so the configured 50 produces a literal 0.5 percent exit.
    """

    def __init__(self, config: T3MovingAverageTrendFollowingConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.t3_factor <= 1.0:
            raise ValueError("t3_factor must be between 0 and 1")
        if not 0.0 <= config.partial_exit_percent <= 100.0:
            raise ValueError("partial_exit_percent must be between 0 and 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.t3 = T3State(config.t3_length, config.t3_factor)
        self.signals = LemonTdfiState(config.lookback_period, config.tdfi_length)
        self.long_trailing_stop: float | None = None
        self.short_trailing_stop: float | None = None
        self.long_exit_levels: ExitLevels | None = None
        self.short_exit_levels: ExitLevels | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_indicators(bar)
        if self._has_pending():
            return

        position = self._open_position()
        is_long = position is not None and position.is_long
        is_short = position is not None and position.is_short
        if position is not None:
            levels = self.long_exit_levels if is_long else self.short_exit_levels
            if levels is not None and exit_triggered(
                is_long=is_long,
                open_price=bar.open.as_double(),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                levels=levels,
            ):
                self._submit_partial_exit(position, is_long)
                return

        if position is not None:
            self._update_trailing(position, bar, is_long)

        if signal.long_entry:
            self.long_trailing_stop = None
            if not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.BUY)
        elif signal.short_entry:
            self.short_trailing_stop = None
            if not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.SELL)

        if position is not None:
            self._refresh_exit_levels(position, is_long)

    def _update_indicators(self, bar: Bar) -> SignalState:
        close = bar.close.as_double()
        t3 = self.t3.update(close)
        return self.signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
            t3,
        )

    def _open_position(self) -> Any | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return positions[0] if positions else None

    def _update_trailing(self, position: Any, bar: Bar, is_long: bool) -> None:
        average_entry = float(position.avg_px_open)
        if is_long:
            self.long_trailing_stop = update_trailing_stop(
                is_long=True,
                average_entry=average_entry,
                favorable_extreme=bar.high.as_double(),
                current_stop=self.long_trailing_stop,
                activation_percent=self.config.trailing_stop_activation_percent,
                trailing_percent=self.config.trailing_stop_percent,
            )
        else:
            self.short_trailing_stop = update_trailing_stop(
                is_long=False,
                average_entry=average_entry,
                favorable_extreme=bar.low.as_double(),
                current_stop=self.short_trailing_stop,
                activation_percent=self.config.trailing_stop_activation_percent,
                trailing_percent=self.config.trailing_stop_percent,
            )

    def _refresh_exit_levels(self, position: Any, is_long: bool) -> None:
        fixed_stops = self.signals.fixed_stops()
        if fixed_stops is None:
            return
        average_entry = float(position.avg_px_open)
        if is_long:
            self.long_exit_levels = build_exit_levels(
                is_long=True,
                average_entry=average_entry,
                fixed_stop=fixed_stops[0],
                trailing_stop=self.long_trailing_stop,
                fixed_risk_reward=self.config.fixed_risk_reward,
            )
        else:
            self.short_exit_levels = build_exit_levels(
                is_long=False,
                average_entry=average_entry,
                fixed_stop=fixed_stops[1],
                trailing_stop=self.short_trailing_stop,
                fixed_risk_reward=self.config.fixed_risk_reward,
            )

    def _submit_partial_exit(self, position: Any, is_long: bool) -> None:
        assert self.instrument is not None
        source_qty_percent = self.config.partial_exit_percent / 100.0
        quantity_value = position.quantity.as_double() * source_qty_percent / 100.0
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            )
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size), round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
