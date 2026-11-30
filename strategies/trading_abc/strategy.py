from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class TradingABCConfig(StrategyConfig, frozen=True):
    """Configuration for the executable FMZ Trading ABC inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    zigzag_period: PositiveInt = 8
    fibonacci_max: float = 0.618
    fibonacci_min: float = 0.382
    error_rate_percent: float = 5.0
    sma_1_length: PositiveInt = 50
    sma_2_length: PositiveInt = 100
    sma_3_length: PositiveInt = 150
    sma_4_length: PositiveInt = 200
    ema_1_length: PositiveInt = 20
    ema_2_length: PositiveInt = 40
    trade_size: float = 1.0
    warmup_days: PositiveInt = 5


class _Ema:
    """Pine-style EMA seeded with the first finite close."""

    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


@dataclass(frozen=True)
class _SignalState:
    """Return structure for signals calculated from one completed bar."""

    long_signal: bool
    short_signal: bool


class _SignalEngine:
    """Stateful completed-bar translation of the FMZ cloud and ABC pattern."""

    def __init__(self, config: TradingABCConfig) -> None:
        self.config = config
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self.ema_1 = _Ema(config.ema_1_length)
        self.ema_2 = _Ema(config.ema_2_length)
        self.trend = 0
        self.previous_upper = 0
        self.previous_lower = 0
        self.direction = 0
        self.zigzag: list[tuple[float, int]] = []
        self.previous_zigzag_value = 0.0
        self.last_zigzag_point = 0.0
        self.abc_bar_count = 0
        self.abc_highs: list[float] = []
        self.abc_lows: list[float] = []

    def update(self, open_: float, high: float, low: float, close: float) -> _SignalState:
        """Update all Pine-compatible state and return this bar's directions."""
        previous_low = self.lows[-1] if self.lows else low
        previous_high = self.highs[-1] if self.highs else high
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        moving_averages = self._moving_averages(close)
        upper = sum(value >= max(open_, close) for value in moving_averages)
        lower = sum(value <= min(open_, close) for value in moving_averages)
        if lower > 0 and upper == 0 and self.previous_lower > 0 and self.previous_upper == 0:
            self.trend = 1
        elif lower == 0 and upper > 0 and self.previous_lower == 0 and self.previous_upper > 0:
            self.trend = -1
        self.previous_upper = upper
        self.previous_lower = lower

        zigzag_changed, pivot_high, pivot_low = self._update_zigzag(high, low)
        there_is_abc = False
        if zigzag_changed and len(self.zigzag) >= 3:
            ma_max = max(moving_averages) if moving_averages else None
            ma_min = min(moving_averages) if moving_averages else None
            long_pattern = pivot_low and self.trend == 1 and self.direction == -1 and ma_max is not None and low < ma_max
            short_pattern = pivot_high and self.trend == -1 and self.direction == 1 and ma_min is not None and high > ma_min
            if long_pattern or short_pattern:
                a, b, c = self.zigzag[0][0], self.zigzag[1][0], self.zigzag[2][0]
                denominator = c - b
                if denominator != 0.0:
                    rate = (a - b) / denominator
                    error_rate = self.config.error_rate_percent / 100.0
                    there_is_abc = (
                        rate >= self.config.fibonacci_min * (1.0 - error_rate)
                        and rate <= self.config.fibonacci_max * (1.0 + error_rate)
                    )

        if there_is_abc:
            self.last_zigzag_point = self.zigzag[0][0]
            self.abc_bar_count = 0
            self.abc_highs = [high]
            self.abc_lows = [low]
        else:
            self.abc_bar_count += 1
            self.abc_highs.append(high)
            self.abc_lows.append(low)

        long_bounced = any(
            min(low, previous_low) <= value and close > value and close > open_
            for value in moving_averages
        )
        short_bounced = any(
            max(high, previous_high) >= value and close < value and close < open_
            for value in moving_averages
        )
        lowest_since_abc = min(self.abc_lows)
        highest_since_abc = max(self.abc_highs)
        long_signal = (
            self.trend == 1
            and self.abc_bar_count <= 6
            and long_bounced
            and lowest_since_abc >= self.last_zigzag_point
        )
        short_signal = (
            self.trend == -1
            and self.abc_bar_count <= 6
            and short_bounced
            and highest_since_abc <= self.last_zigzag_point
        )
        return _SignalState(long_signal=long_signal, short_signal=short_signal)

    def _moving_averages(self, close: float) -> list[float]:
        """Return only initialized averages, matching comparisons against Pine na."""
        values: list[float] = []
        for length in (
            self.config.sma_1_length,
            self.config.sma_2_length,
            self.config.sma_3_length,
            self.config.sma_4_length,
        ):
            if len(self.closes) >= length:
                values.append(sum(self.closes[-length:]) / length)
        values.append(self.ema_1.update(close))
        values.append(self.ema_2.update(close))
        return values

    def _update_zigzag(self, high: float, low: float) -> tuple[bool, bool, bool]:
        """Update the five-point newest-first ZigZag and report its value change."""
        period = self.config.zigzag_period
        pivot_high = high == max(self.highs[-period:])
        pivot_low = low == min(self.lows[-period:])
        old_direction = self.direction
        if pivot_high and not pivot_low:
            self.direction = 1
        elif pivot_low and not pivot_high:
            self.direction = -1

        if pivot_high or pivot_low:
            value = high if self.direction == 1 else low
            if self.direction != old_direction:
                self.zigzag.insert(0, (value, len(self.closes) - 1))
            elif not self.zigzag:
                self.zigzag.insert(0, (value, len(self.closes) - 1))
            elif (self.direction == 1 and value > self.zigzag[0][0]) or (
                self.direction == -1 and value < self.zigzag[0][0]
            ):
                self.zigzag[0] = (value, len(self.closes) - 1)
            del self.zigzag[5:]

        current_value = self.zigzag[0][0] if self.zigzag else 0.0
        changed = current_value != self.previous_zigzag_value
        self.previous_zigzag_value = current_value
        return changed, pivot_high, pivot_low


class TradingABC(Strategy):
    """FMZ Trading ABC strategy with net-position reversal semantics."""

    def __init__(self, config: TradingABCConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signals = _SignalEngine(config)
        self.pending_reversal: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        state = self._update(bar)
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        desired = OrderSide.BUY if state.long_signal else OrderSide.SELL if state.short_signal else None
        if desired is None:
            return
        if (is_long and desired == OrderSide.BUY) or (is_short and desired == OrderSide.SELL):
            return
        if is_long or is_short:
            self.pending_reversal = desired
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(desired)

    def on_position_closed(self, event) -> None:
        """Submit the opposite FMZ entry after the current net position closes."""
        if self.pending_reversal is None:
            return
        side = self.pending_reversal
        self.pending_reversal = None
        self._enter(side)

    def _update(self, bar: Bar) -> _SignalState:
        """Update the pure signal engine from a completed Nautilus bar."""
        return self.signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _enter(self, side: OrderSide) -> None:
        try:
            quantity = self.instrument.make_qty(self.config.trade_size)  # type: ignore[union-attr]
        except ValueError:
            self.log.warning(f"Configured quantity is invalid for the instrument: {self.config.instrument_id}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
