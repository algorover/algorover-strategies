from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan
from math import pi
from math import sqrt
from typing import Literal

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
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "johnys-bot"
SignalSide = Literal[-1, 0, 1]


class RollingSma:
    """Calculate a fixed-window simple average after a complete warm-up."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.value = sum(self.values) / self.period if len(self.values) == self.period else None
        return self.value


class PineEma:
    """Calculate Pine EMA values using an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class PineRma:
    """Calculate Pine RMA values using an SMA seed."""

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
            self.value = ((self.period - 1.0) * self.value + value) / self.period
        return self.value


class SourceRsi:
    """Calculate the standard Pine RSI used by the reversal branch."""

    def __init__(self, period: int) -> None:
        self.gain = PineRma(period)
        self.loss = PineRma(period)
        self.previous: float | None = None
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is not None:
            change = value - self.previous
            gain = self.gain.update(max(change, 0.0))
            loss = self.loss.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                self.value = 100.0 if loss == 0.0 else 100.0 - 100.0 / (1.0 + gain / loss)
        self.previous = value
        return self.value


class MasanakamuraAdx:
    """Reproduce the source's default recursive MASANAKAMURA ADX."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.smoothed_tr = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.previous_high = 0.0
        self.previous_low = 0.0
        self.previous_close = 0.0
        self.dx = RollingSma(period)
        self.plus: float | None = None
        self.minus: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        up_move = high - self.previous_high
        down_move = self.previous_low - low
        plus = max(up_move, 0.0) if up_move > down_move else 0.0
        minus = max(down_move, 0.0) if down_move > up_move else 0.0
        self.smoothed_tr += true_range - self.smoothed_tr / self.period
        self.smoothed_plus += plus - self.smoothed_plus / self.period
        self.smoothed_minus += minus - self.smoothed_minus / self.period
        if self.smoothed_tr > 0.0:
            self.plus = 100.0 * self.smoothed_plus / self.smoothed_tr
            self.minus = 100.0 * self.smoothed_minus / self.smoothed_tr
            total = self.plus + self.minus
            self.value = self.dx.update(100.0 * abs(self.plus - self.minus) / total) if total else None
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close


class SourceCloud:
    """Reproduce the source Hilbert-derived adaptive KAMA direction."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.sources: deque[float] = deque(maxlen=max(period + 1, 7))
        self.smooth: deque[float] = deque(maxlen=7)
        self.detrender: deque[float] = deque(maxlen=7)
        self.i1: deque[float] = deque(maxlen=7)
        self.q1: deque[float] = deque(maxlen=7)
        self.i2_previous = 0.0
        self.q2_previous = 0.0
        self.re_previous = 0.0
        self.im_previous = 0.0
        self.mesa_previous = 0.0
        self.phase_previous = 0.0
        self.kama_previous = 0.0
        self.direction: SignalSide = 0

    @staticmethod
    def _lag(values: deque[float], lag: int) -> float:
        return values[-1 - lag] if len(values) > lag else 0.0

    def _hilbert(self, values: deque[float]) -> float:
        return (
            0.0962 * self._lag(values, 0)
            + 0.5769 * self._lag(values, 2)
            - 0.5769 * self._lag(values, 4)
            - 0.0962 * self._lag(values, 6)
        )

    def update(self, source: float) -> None:
        self.sources.append(source)
        if len(self.sources) <= self.period:
            return
        changes = [abs(self.sources[index] - self.sources[index - 1]) for index in range(1, len(self.sources))]
        denominator = sum(changes[-self.period :])
        efficiency = abs(self.sources[-1] - self.sources[-1 - self.period]) / denominator if denominator else 0.0
        smooth_value = (
            4.0 * source
            + 3.0 * self._lag(self.sources, 1)
            + 2.0 * self._lag(self.sources, 2)
            + self._lag(self.sources, 3)
        ) / 10.0
        self.smooth.append(smooth_value)
        multiplier = 0.075 * self.mesa_previous + 0.54
        detrender = self._hilbert(self.smooth) * multiplier
        self.detrender.append(detrender)
        i1 = self._lag(self.detrender, 3)
        self.i1.append(i1)
        q1 = self._hilbert(self.detrender) * multiplier
        self.q1.append(q1)
        ji = self._hilbert(self.i1) * multiplier
        jq = self._hilbert(self.q1) * multiplier
        i2 = 0.2 * (i1 - jq) + 0.8 * self.i2_previous
        q2 = 0.2 * (q1 + ji) + 0.8 * self.q2_previous
        re_value = 0.2 * (i2 * self.i2_previous + q2 * self.q2_previous) + 0.8 * self.re_previous
        im_value = 0.2 * (i2 * self.q2_previous - q2 * self.i2_previous) + 0.8 * self.im_previous
        mesa = self.mesa_previous
        if re_value != 0.0 and im_value != 0.0:
            angle = atan(im_value / re_value)
            if angle != 0.0:
                mesa = 2.0 * pi / angle
        if self.mesa_previous > 0.0:
            mesa = min(mesa, 1.5 * self.mesa_previous)
            mesa = max(mesa, 0.67 * self.mesa_previous)
        mesa = min(max(mesa, 6.0), 50.0)
        mesa = 0.2 * mesa + 0.8 * self.mesa_previous
        phase = 180.0 / pi * atan(q1 / i1) if i1 != 0.0 else 0.0
        delta_phase = max(self.phase_previous - phase, 1.0)
        fast_alpha = max(efficiency / delta_phase, efficiency * 0.1)
        slow_alpha = fast_alpha / 2.0
        alpha = (efficiency * (slow_alpha - fast_alpha) + fast_alpha) ** 2
        kama = alpha * source + (1.0 - alpha) * self.kama_previous
        self.direction = 1 if kama > self.kama_previous else -1 if kama < self.kama_previous else 0
        self.i2_previous = i2
        self.q2_previous = q2
        self.re_previous = re_value
        self.im_previous = im_value
        self.mesa_previous = mesa
        self.phase_previous = phase
        self.kama_previous = kama


class SourcePsar:
    """Calculate the source Parabolic SAR with the configured acceleration values."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.bars: deque[tuple[float, float, float]] = deque(maxlen=3)
        self.value: float | None = None
        self.extreme = 0.0
        self.acceleration = start
        self.uptrend = True

    def update(self, high: float, low: float, close: float) -> None:
        self.bars.append((high, low, close))
        if len(self.bars) < 2:
            return
        if self.value is None:
            previous = self.bars[-2]
            self.uptrend = close >= previous[2]
            self.extreme = high if self.uptrend else low
            self.value = previous[1] if self.uptrend else previous[0]
            self.acceleration = self.start
            return
        candidate = self.value + self.acceleration * (self.extreme - self.value)
        if self.uptrend:
            candidate = min(candidate, self.bars[-2][1])
            if len(self.bars) == 3:
                candidate = min(candidate, self.bars[-3][1])
            if low < candidate:
                self.uptrend = False
                candidate = self.extreme
                self.extreme = low
                self.acceleration = self.start
            elif high > self.extreme:
                self.extreme = high
                self.acceleration = min(self.acceleration + self.increment, self.maximum)
        else:
            candidate = max(candidate, self.bars[-2][0])
            if len(self.bars) == 3:
                candidate = max(candidate, self.bars[-3][0])
            if high > candidate:
                self.uptrend = True
                candidate = self.extreme
                self.extreme = high
                self.acceleration = self.start
            elif low < self.extreme:
                self.extreme = low
                self.acceleration = min(self.acceleration + self.increment, self.maximum)
        self.value = candidate


class RangeFilter:
    """Calculate the source double-EMA range filter and its direction counters."""

    def __init__(self, period: int, multiplier: float) -> None:
        self.first = PineEma(period)
        self.second = PineEma(period * 2 - 1)
        self.multiplier = multiplier
        self.previous_source: float | None = None
        self.filtered: float | None = None
        self.upward = 0
        self.downward = 0
        self.range: float | None = None

    def update(self, source: float) -> None:
        if self.previous_source is None:
            self.previous_source = source
            self.filtered = source
            return
        average = self.first.update(abs(source - self.previous_source))
        smooth = self.second.update(average) if average is not None else None
        self.previous_source = source
        if smooth is None or self.filtered is None:
            return
        self.range = smooth * self.multiplier
        old = self.filtered
        if source > old:
            self.filtered = old if source - self.range < old else source - self.range
        else:
            self.filtered = old if source + self.range > old else source + self.range
        if self.filtered > old:
            self.upward += 1
            self.downward = 0
        elif self.filtered < old:
            self.downward += 1
            self.upward = 0


class VolumeRsi:
    """Calculate the source price-change RSI weighted by volume."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.up_average = 0.0
        self.down_average = 0.0
        self.value: float | None = None

    def update(self, source: float, volume: float) -> None:
        if self.previous is None:
            self.previous = source
            return
        change = source - self.previous
        up = abs(change) * volume if change > 0.0 else 0.0
        down = abs(change) * volume if change < 0.0 else 0.0
        self.up_average = (up + self.up_average * (self.period - 1.0)) / self.period
        self.down_average = (down + self.down_average * (self.period - 1.0)) / self.period
        total = self.up_average + self.down_average
        self.value = 100.0 * self.up_average / total if total else None
        self.previous = source


class PivotReversal:
    """Track delayed source pivots and return reversal direction changes."""

    def __init__(self, left: int, right: int, overbought: float, oversold: float) -> None:
        self.left = left
        self.right = right
        self.overbought = overbought
        self.oversold = oversold
        self.highs: deque[float] = deque(maxlen=left + right + 1)
        self.lows: deque[float] = deque(maxlen=left + right + 1)
        self.high_price: float | None = None
        self.low_price: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.state = 0

    def update(self, high: float, low: float, rsi: float | None, price_increment: float) -> SignalSide:
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) == self.highs.maxlen:
            candidate_high = list(self.highs)[self.left]
            candidate_low = list(self.lows)[self.left]
            if candidate_high == max(self.highs):
                self.high_price = candidate_high
            if candidate_low == min(self.lows):
                self.low_price = candidate_low
        prior_state = self.state
        if self.high_price is not None and self.previous_high is not None:
            level = self.high_price + price_increment
            if high > level and self.previous_high <= level:
                self.state = 1
        if self.low_price is not None and self.previous_low is not None:
            level = self.low_price - price_increment
            if low < level and self.previous_low >= level:
                self.state = -1
        self.previous_high = high
        self.previous_low = low
        if rsi is None:
            return 0
        if prior_state == -1 and self.state == 1 and rsi < self.overbought:
            return 1
        if prior_state == 1 and self.state == -1 and rsi > self.oversold:
            return -1
        return 0


def bracket_exit_reason(
    side: SignalSide,
    entry: float,
    open_price: float,
    high: float,
    low: float,
    take_profit: float,
    stop_loss: float,
) -> str | None:
    """Return the first source bracket hit using Pine's inferred intrabar path."""
    if side == 0:
        return None
    target = entry * (1.0 + take_profit * side)
    stop = entry * (1.0 - stop_loss * side)
    target_hit = high >= target if side == 1 else low <= target
    stop_hit = low <= stop if side == 1 else high >= stop
    if target_hit and stop_hit:
        high_first = abs(open_price - high) < abs(open_price - low)
        if side == 1:
            return "take_profit" if high_first else "stop_loss"
        return "stop_loss" if high_first else "take_profit"
    if target_hit:
        return "take_profit"
    if stop_hit:
        return "stop_loss"
    return None


def combine_source_conditions(
    *,
    long_basic: bool,
    short_basic: bool,
    long_bollinger: bool,
    short_bollinger: bool,
    long_reversal: bool,
    short_reversal: bool,
) -> SignalSide:
    """Combine the source basic, Bollinger, and reversal branches in source order."""
    if long_basic or long_bollinger or long_reversal:
        return 1
    if short_basic or short_bollinger or short_reversal:
        return -1
    return 0


class JohnysBotSignalEngine:
    """Maintain source indicator state and emit the completed-bar direction."""

    def __init__(self, config: JohnysBotStrategyConfig) -> None:
        self.config = config
        self.adx = MasanakamuraAdx(config.adx_length)
        self.cloud = SourceCloud(config.cloud_length)
        self.psar = SourcePsar(config.sar_start, config.sar_increment, config.sar_maximum)
        self.range_filter = RangeFilter(config.range_period, config.range_multiplier)
        self.macd_fast = PineEma(config.macd_fast_length)
        self.macd_slow = PineEma(config.macd_slow_length)
        self.macd_signal = RollingSma(config.macd_signal_length)
        self.volume_rsi = VolumeRsi(config.volume_rsi_length)
        self.volume_average = RollingSma(config.volume_length)
        self.bb_values: deque[float] = deque(maxlen=config.bb_period)
        self.fast_ma = PineEma(config.ma_length)
        self.previous_fast_ma: float | None = None
        self.reversal_rsi = SourceRsi(14)
        self.reversal = PivotReversal(
            config.pivot_left_bars,
            config.pivot_right_bars,
            config.reversal_rsi_overbought,
            config.reversal_rsi_oversold,
        )

    def update(
        self,
        high: float,
        low: float,
        close: float,
        open_price: float,
        volume: float,
        price_increment: float = 0.0,
    ) -> SignalSide:
        """Return -1, 0, or 1 after updating all source indicators."""
        source = high
        self.adx.update(high, low, close)
        self.cloud.update(source)
        self.psar.update(high, low, close)
        self.range_filter.update(source)
        fast = self.macd_fast.update(source)
        slow = self.macd_slow.update(source)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self.macd_signal.update(macd) if macd is not None else None
        self.volume_rsi.update(source, volume)
        volume_average = self.volume_average.update(volume)
        self.bb_values.append(source)
        upper_band: float | None = None
        lower_band: float | None = None
        if len(self.bb_values) == self.config.bb_period:
            mean = sum(self.bb_values) / self.config.bb_period
            deviation = sqrt(sum((value - mean) ** 2 for value in self.bb_values) / self.config.bb_period)
            upper_band = mean + deviation * self.config.bb_deviation
            lower_band = mean - deviation * self.config.bb_deviation
        moving_average = self.fast_ma.update(source)
        ma_direction = 0
        if moving_average is not None and self.previous_fast_ma is not None:
            ma_direction = 1 if moving_average > self.previous_fast_ma else -1 if moving_average < self.previous_fast_ma else 0
        if moving_average is not None:
            self.previous_fast_ma = moving_average
        reversal_rsi = self.reversal_rsi.update(close)
        reversal = self.reversal.update(high, low, reversal_rsi, price_increment)

        if (
            self.adx.value is None
            or self.adx.plus is None
            or self.adx.minus is None
            or self.psar.value is None
            or self.range_filter.range is None
            or macd is None
            or signal is None
            or self.volume_rsi.value is None
            or volume_average is None
            or upper_band is None
            or lower_band is None
        ):
            return 0
        long_adx = self.adx.plus > self.adx.minus and self.adx.value > self.config.adx_threshold
        short_adx = self.adx.plus < self.adx.minus and self.adx.value > self.config.adx_threshold
        long_sar = self.psar.value < close
        short_sar = self.psar.value > close
        filtered = self.range_filter.filtered
        assert filtered is not None
        long_range = high > filtered + self.range_filter.range and self.range_filter.upward > 0
        short_range = low < filtered - self.range_filter.range and self.range_filter.downward > 0
        long_rsi = self.volume_rsi.value > 52.0
        short_rsi = self.volume_rsi.value < 52.0
        volume_condition = volume > volume_average * self.config.volume_multiplier
        long_basic = (
            long_adx
            and self.cloud.direction == 1
            and long_sar
            and long_range
            and macd > signal
            and long_rsi
            and ma_direction == 1
            and volume_condition
        )
        short_basic = (
            short_adx
            and self.cloud.direction == -1
            and short_sar
            and short_range
            and macd < signal
            and short_rsi
            and ma_direction == -1
            and volume_condition
        )
        return combine_source_conditions(
            long_basic=long_basic,
            short_basic=short_basic,
            long_bollinger=open_price > upper_band and long_adx and long_sar and long_rsi,
            short_bollinger=open_price < lower_band and short_adx and short_sar and short_rsi,
            long_reversal=reversal == 1 and long_adx and long_sar and volume_condition,
            short_reversal=reversal == -1 and short_adx and short_sar and volume_condition,
        )


class JohnysBotStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 363970."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 13
    adx_threshold: PositiveFloat = 15.0
    cloud_length: PositiveInt = 7
    sar_start: PositiveFloat = 0.015
    sar_increment: PositiveFloat = 0.018
    sar_maximum: PositiveFloat = 0.1
    range_period: PositiveInt = 10
    range_multiplier: PositiveFloat = 1.5
    macd_fast_length: PositiveInt = 6
    macd_slow_length: PositiveInt = 8
    macd_signal_length: PositiveInt = 17
    volume_multiplier: PositiveFloat = 0.8
    volume_length: PositiveInt = 37
    volume_rsi_length: PositiveInt = 25
    bb_period: PositiveInt = 10
    bb_deviation: PositiveFloat = 2.1
    ma_length: PositiveInt = 66
    pivot_left_bars: PositiveInt = 15
    pivot_right_bars: PositiveInt = 7
    reversal_rsi_overbought: PositiveFloat = 64.0
    reversal_rsi_oversold: PositiveFloat = 34.0
    take_profit: PositiveFloat = 0.015
    stop_loss: PositiveFloat = 0.072
    warmup_days: PositiveInt = 30
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class JohnysBotStrategy(Strategy):
    """Four-hour dual-direction trend strategy migrated from FMZ 363970.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed ``quantity`` is
    mapped to ``order_fraction``); one netting position. A reversal closes the open
    position reduce-only first and defers the new side until ``on_position_closed``
    proves the account flat with no pending orders, instead of one netting order
    that adds the open size. The source percent stop latches (cancel open orders,
    keep closing reduce-only) until flat with nothing pending; no entry on that path.
    An open position without bracket state (e.g. after a restart) rebuilds its
    brackets from the actual average entry price, or exits when no strategy position
    record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart bracket rebuild and stop exit latch.
    """

    def __init__(self, config: JohnysBotStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss < 1.0:
            raise ValueError("stop_loss must be at least 0.001 and below 1")
        if not 0.0 < config.take_profit < 1.0:
            raise ValueError("take_profit must be positive and below 1")
        self._exit_pending = False
        self._deferred_entry: tuple[SignalSide, float] | None = None
        self.instrument: Instrument | None = None
        self.engine = JohnysBotSignalEngine(config)
        self.intended_side: SignalSide = 0
        self.intended_entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        assert self.instrument is not None
        signal = self.engine.update(
            high,
            low,
            close,
            open_price,
            volume,
            self.instrument.price_increment.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if (
            in_position
            and not self._exit_pending
            and self.intended_entry is None
            and not self._has_pending()
            and not self._rebuild_bracket(long=is_long)
        ):
            # Net position without a strategy position record: exit, never hold unprotected.
            self._exit_pending = True
        if not self._exit_pending and self.intended_entry is not None:
            reason = bracket_exit_reason(
                self.intended_side,
                self.intended_entry,
                open_price,
                high,
                low,
                self.config.take_profit,
                self.config.stop_loss,
            )
            if reason is not None:
                self.intended_side = 0
                self.intended_entry = None
                if reason == "stop_loss":
                    self._exit_pending = True
                else:
                    self.close_all_positions(trade_id, reduce_only=True)
        if self._exit_pending:
            self.intended_side = 0
            self.intended_entry = None
            if self._latch_exit(in_position):
                return
        if signal == 0 or signal == self.intended_side or self._has_pending():
            return
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            # Close the opposite position first; open only once actually flat.
            self.intended_side = 0
            self.intended_entry = None
            self._deferred_entry = (signal, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._submit_entry(signal, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(target, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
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

    def _rebuild_bracket(self, *, long: bool) -> bool:
        """Rebuild missing bracket state from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self.intended_side = 1 if long else -1
        self.intended_entry = entry
        return True

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, target: SignalSide, price: float) -> None:
        """Submit one managed market opening and record its source bracket anchor."""
        quantity = self._qty(price)
        if quantity is None:
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self.intended_side = target
        self.intended_entry = price

    def _qty(self, price: float):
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.engine = JohnysBotSignalEngine(self.config)
        self.intended_side = 0
        self.intended_entry = None
