from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class HeikinAshiBar:
    """Hold one recursively calculated Heikin-Ashi candle."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class SignalSnapshot:
    """Describe the source strategy decisions produced by one completed bar."""

    enter_long: bool = False
    enter_short: bool = False
    exit_on_cross: bool = False


class HeikinAshiState:
    """Build TradingView-style Heikin-Ashi bars from source OHLC bars."""

    def __init__(self) -> None:
        self.previous_open: float | None = None
        self.previous_close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> HeikinAshiBar:
        synthetic_close = (open_ + high + low + close) / 4.0
        if self.previous_open is None or self.previous_close is None:
            synthetic_open = (open_ + close) / 2.0
        else:
            synthetic_open = (self.previous_open + self.previous_close) / 2.0
        result = HeikinAshiBar(
            open=synthetic_open,
            high=max(high, synthetic_open, synthetic_close),
            low=min(low, synthetic_open, synthetic_close),
            close=synthetic_close,
        )
        self.previous_open = result.open
        self.previous_close = result.close
        return result


class RmaState:
    """Calculate Pine's running moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class EmaState:
    """Calculate Pine's EMA with the first source value as its recursive seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class RsiState:
    """Calculate Pine RSI from independently smoothed gains and losses."""

    def __init__(self, period: int) -> None:
        self.previous: float | None = None
        self.gain = RmaState(period)
        self.loss = RmaState(period)

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_gain = self.gain.update(max(change, 0.0))
        average_loss = self.loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


def weighted_moving_average(values: list[float], period: int) -> float | None:
    """Return a weighted average for the final window, or None before warm-up."""
    if len(values) < period:
        return None
    window = values[-period:]
    denominator = period * (period + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


class HmaState:
    """Calculate Pine's Hull moving average from weighted moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.half_period = max(1, period // 2)
        self.root_period = max(1, round(sqrt(period)))
        self.values: list[float] = []
        self.intermediate: list[float] = []

    def update(self, value: float) -> float | None:
        self.values.append(value)
        half = weighted_moving_average(self.values, self.half_period)
        full = weighted_moving_average(self.values, self.period)
        if half is None or full is None:
            return None
        self.intermediate.append(2.0 * half - full)
        return weighted_moving_average(self.intermediate, self.root_period)


class CciTrailingStopState:
    """Reproduce the CCI-selected ATR trailing line used for entries and exits."""

    def __init__(self, cci_period: int, atr_period: int, multiplier: float) -> None:
        self.cci_period = cci_period
        self.multiplier = multiplier
        self.source_values: deque[float] = deque(maxlen=cci_period)
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.previous_close: float | None = None
        self.previous_cci: float | None = None
        self.previous_buffer_up: float | None = None
        self.previous_buffer_down: float | None = None
        self.previous_line: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        self.previous_close = close
        self.true_ranges.append(true_range)
        self.source_values.append(close)
        if len(self.true_ranges) < self.true_ranges.maxlen or len(self.source_values) < self.cci_period:
            return None

        source_sma = sum(self.source_values) / self.cci_period
        mean_deviation = sum(abs(value - source_sma) for value in self.source_values) / self.cci_period
        cci = 0.0 if mean_deviation == 0.0 else (self.source_values[-1] - source_sma) / (0.015 * mean_deviation)
        atr_sma = sum(self.true_ranges) / len(self.true_ranges)
        buffer_down = high + self.multiplier * atr_sma
        buffer_up = low - self.multiplier * atr_sma

        if self.previous_cci is not None and self.previous_cci < 0.0 <= cci:
            if self.previous_buffer_down is not None:
                buffer_up = self.previous_buffer_down
        if self.previous_cci is not None and self.previous_cci > 0.0 >= cci:
            if self.previous_buffer_up is not None:
                buffer_down = self.previous_buffer_up
        if cci >= 0.0 and self.previous_buffer_up is not None:
            buffer_up = max(buffer_up, self.previous_buffer_up)
        if cci <= 0.0 and self.previous_buffer_down is not None:
            buffer_down = min(buffer_down, self.previous_buffer_down)

        line = buffer_up if cci >= 0.0 else buffer_down
        self.previous_cci = cci
        self.previous_buffer_up = buffer_up
        self.previous_buffer_down = buffer_down
        self.previous_line = line
        return line


class SourceSupertrendState:
    """Reproduce the custom source Supertrend using raw ATR and Heikin-Ashi direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.factor = factor
        self.atr = RmaState(atr_period)
        self.previous_source_close: float | None = None
        self.previous_heikin_close: float | None = None
        self.previous_trend_up: float | None = None
        self.previous_trend_down: float | None = None
        self.previous_trend = 1

    def update(self, high: float, low: float, close: float, heikin_close: float) -> float | None:
        true_range = high - low
        if self.previous_source_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_source_close),
                abs(low - self.previous_source_close),
            )
        atr = self.atr.update(true_range)
        previous_source_close = self.previous_source_close
        previous_heikin_close = self.previous_heikin_close
        self.previous_source_close = close
        self.previous_heikin_close = heikin_close
        if atr is None:
            return None

        midpoint = (high + low) / 2.0
        trend_up = midpoint - self.factor * atr
        trend_down = midpoint + self.factor * atr
        if self.previous_trend_up is not None and previous_heikin_close is not None:
            if previous_heikin_close > self.previous_trend_up:
                trend_up = max(trend_up, self.previous_trend_up)
        if self.previous_trend_down is not None and previous_heikin_close is not None:
            if previous_heikin_close < self.previous_trend_down:
                trend_down = min(trend_down, self.previous_trend_down)

        trend = self.previous_trend
        if self.previous_trend_down is not None and heikin_close > self.previous_trend_down:
            trend = 1
        elif self.previous_trend_up is not None and heikin_close < self.previous_trend_up:
            trend = -1
        self.previous_trend_up = trend_up
        self.previous_trend_down = trend_down
        self.previous_trend = trend
        return trend_up if trend == 1 else trend_down


def crossed(previous_a: float | None, previous_b: float | None, current_a: float, current_b: float) -> bool:
    """Return Pine-style bidirectional crossing with equality accepted on the prior bar."""
    if previous_a is None or previous_b is None:
        return False
    return (current_a > current_b and previous_a <= previous_b) or (
        current_a < current_b and previous_a >= previous_b
    )


def next_latch(previous: int, entry: bool, exit_on_cross: bool) -> int:
    """Apply the source entry-first latch transition."""
    if entry:
        return 1
    if exit_on_cross:
        return 2
    return previous


class SourceSignalState:
    """Evaluate the complete FMZ bar logic while preserving both entry latches."""

    def __init__(
        self,
        atr_period: int = 4,
        factor: float = 2.0,
        cci_period: int = 20,
        cci_atr_period: int = 5,
        cci_multiplier: float = 1.0,
    ) -> None:
        self.heikin_ashi = HeikinAshiState()
        self.supertrend = SourceSupertrendState(atr_period, factor)
        self.trailing = CciTrailingStopState(cci_period, cci_atr_period, cci_multiplier)
        self.ema = EmaState(20)
        self.hma = HmaState(15)
        self.rsi = RsiState(14)
        self.previous_close: float | None = None
        self.previous_trailing: float | None = None
        self.long_latch = 0
        self.short_latch = 0

    def update(self, open_: float, high: float, low: float, close: float) -> SignalSnapshot:
        synthetic = self.heikin_ashi.update(open_, high, low, close)
        supertrend = self.supertrend.update(high, low, close, synthetic.close)
        trailing = self.trailing.update(high, low, close)
        ema = self.ema.update(synthetic.close)
        hma = self.hma.update(synthetic.close)
        rsi = self.rsi.update(close)

        previous_close = self.previous_close
        previous_trailing = self.previous_trailing
        exit_on_cross = False
        buy = False
        sell = False
        if trailing is not None and supertrend is not None:
            exit_on_cross = crossed(previous_close, previous_trailing, close, trailing)
            close_up = (hma is not None and synthetic.close > hma and synthetic.low < hma) or (
                ema is not None and synthetic.close > ema and synthetic.low < ema
            )
            close_down = (hma is not None and synthetic.close < hma and synthetic.high > hma) or (
                ema is not None and synthetic.close < ema and synthetic.high > ema
            )
            higher_timeframe_line = previous_trailing
            buy = (
                synthetic.open == synthetic.low
                and close_up
                and synthetic.close > supertrend
                and higher_timeframe_line is not None
                and close > higher_timeframe_line
            )
            sell = (
                synthetic.open == synthetic.high
                and close_down
                and rsi is not None
                and rsi < 55.0
                and synthetic.close < supertrend
                and higher_timeframe_line is not None
                and close < higher_timeframe_line
            )

        previous_long_latch = self.long_latch
        previous_short_latch = self.short_latch
        self.long_latch = next_latch(self.long_latch, buy, exit_on_cross)
        self.short_latch = next_latch(self.short_latch, sell, exit_on_cross)

        self.previous_close = close
        self.previous_trailing = trailing
        return SignalSnapshot(
            enter_long=self.long_latch != previous_long_latch and self.long_latch == 1,
            enter_short=self.short_latch != previous_short_latch and self.short_latch == 1,
            exit_on_cross=exit_on_cross,
        )


def is_market_close(ts_event_ns: int, exit_hour: int, exit_minute: int, bar_minutes: int = 240) -> bool:
    """Return true when a completed bar's opening time first reaches the UTC exit."""
    bar_close = datetime.fromtimestamp(ts_event_ns / 1_000_000_000, tz=timezone.utc)
    current = bar_close - timedelta(minutes=bar_minutes)
    previous = current - timedelta(minutes=bar_minutes)
    current_minutes = current.hour * 60 + current.minute
    previous_minutes = previous.hour * 60 + previous.minute if previous.date() == current.date() else -1
    exit_minutes = exit_hour * 60 + exit_minute
    return previous_minutes < exit_minutes <= current_minutes


class HeikinAshiSupertrendTrailingStopStrategyConfig(StrategyConfig, frozen=True):
    """Configure the FMZ 441178 Heikin-Ashi Supertrend trailing-stop strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 4
    factor: PositiveFloat = 2.0
    cci_period: PositiveInt = 20
    cci_atr_period: PositiveInt = 5
    cci_multiplier: PositiveFloat = 1.0
    exit_hour: PositiveInt = 15
    exit_minute: PositiveInt = 15
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1


class HeikinAshiSupertrendTrailingStopStrategy(Strategy):
    """Trade FMZ 441178 signals and close positions on line crosses or the daily exit."""

    def __init__(self, config: HeikinAshiSupertrendTrailingStopStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signals = SourceSignalState(
            atr_period=config.atr_period,
            factor=config.factor,
            cci_period=config.cci_period,
            cci_atr_period=config.cci_atr_period,
            cci_multiplier=config.cci_multiplier,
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
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        snapshot = self.signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        market_close = is_market_close(
            bar.ts_event,
            self.config.exit_hour,
            self.config.exit_minute,
        )
        if snapshot.exit_on_cross or market_close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if snapshot.enter_long:
            self._enter(OrderSide.BUY)
        if snapshot.enter_short:
            self._enter(OrderSide.SELL)

    def _enter(self, side: OrderSide) -> None:
        """Submit a netting-aware market entry, doubling quantity for reversals."""
        assert self.instrument is not None
        is_reversal = (side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id)) or (
            side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id)
        )
        try:
            quantity = self.instrument.make_qty(
                self.config.quantity * (2.0 if is_reversal else 1.0),
                round_down=True,
            )
        except ValueError:
            self.log.warning(f"Configured order quantity is below the minimum: {self.config.quantity}")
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signals = SourceSignalState(
            atr_period=self.config.atr_period,
            factor=self.config.factor,
            cci_period=self.config.cci_period,
            cci_atr_period=self.config.cci_atr_period,
            cci_multiplier=self.config.cci_multiplier,
        )
