from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class EmaState:
    """Calculate a Pine-style EMA seeded by a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class TripleEmaState:
    """Apply three identical EMA stages in sequence."""

    def __init__(self, period: int) -> None:
        self._stages = (EmaState(period), EmaState(period), EmaState(period))

    def update(self, value: float) -> float | None:
        current: float | None = value
        for stage in self._stages:
            if current is None:
                return None
            current = stage.update(current)
        return current


class KeltnerChannelState:
    """Track the source channel based on triple-smoothed highs, lows, and range."""

    def __init__(self, length: int, multiplier: float, use_true_range: bool) -> None:
        self.multiplier = multiplier
        self.use_true_range = use_true_range
        self._high = TripleEmaState(length)
        self._low = TripleEmaState(length)
        self._range = TripleEmaState(length)
        self._previous_close: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float, float] | None:
        price_range = high - low
        if self.use_true_range and self._previous_close is not None:
            price_range = max(
                price_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        smoothed_high = self._high.update(high)
        smoothed_low = self._low.update(low)
        smoothed_range = self._range.update(price_range)
        if smoothed_high is None or smoothed_low is None or smoothed_range is None:
            return None

        upper = smoothed_high + smoothed_range * self.multiplier
        lower = smoothed_low - smoothed_range * self.multiplier
        middle = (upper + lower) / 2.0
        return upper, lower, middle


def breakout_direction(close: float, upper: float, lower: float) -> int:
    """Return 1 above the upper channel, -1 below the lower channel, or 0."""
    if close > upper:
        return 1
    if close < lower:
        return -1
    return 0


class TripleEmaKeltnerBreakoutConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_true_range: bool = True
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.618
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class TripleEmaKeltnerBreakout(Strategy):
    """Trade breakouts of the FMZ triple-EMA Keltner channel.

    A close above or below the corresponding channel reverses an opposing
    position. While a position is open, the channel midpoint is the stop level.
    The source stop entries are marketable after their close-based condition, so
    this bar strategy submits market orders at the next available execution.
    """

    def __init__(self, config: TripleEmaKeltnerBreakoutConfig) -> None:
        super().__init__(config)
        if int(config.length) < 5:
            raise ValueError("length must be at least 5")
        if float(config.multiplier) < 0.1:
            raise ValueError("multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._channel = KeltnerChannelState(
            int(config.length),
            float(config.multiplier),
            bool(config.use_true_range),
        )
        self._active_stop: float | None = None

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
            self._update_channel(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        stop_touched = self._stop_was_touched(bar, is_long, is_short)
        channel = self._update_channel(bar)
        if stop_touched:
            self._close_position()
            self._active_stop = None
            return
        if channel is None:
            return

        upper, lower, middle = channel
        self._active_stop = middle if is_long or is_short else None
        if self._has_pending():
            return

        direction = breakout_direction(bar.close.as_double(), upper, lower)
        if direction == 1 and not is_long:
            if is_short:
                self._close_position()
            self._enter(OrderSide.BUY)
            self._active_stop = middle
        elif direction == -1 and not is_short:
            if is_long:
                self._close_position()
            self._enter(OrderSide.SELL)
            self._active_stop = middle

    def _update_channel(self, bar: Bar) -> tuple[float, float, float] | None:
        return self._channel.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _stop_was_touched(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if self._active_stop is None:
            return False
        if is_long:
            return bar.low.as_double() <= self._active_stop
        if is_short:
            return bar.high.as_double() >= self._active_stop
        return False

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._channel = KeltnerChannelState(
            int(self.config.length),
            float(self.config.multiplier),
            bool(self.config.use_true_range),
        )
        self._active_stop = None
