from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vitalik-scalpe"


class VitalikScalpeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 22
    adx_threshold: float = 13.0
    pivot_left: PositiveInt = 7
    pivot_right: PositiveInt = 8
    volume_multiplier: PositiveFloat = 1.8
    volume_length: PositiveInt = 33
    sar_start: PositiveFloat = 0.7
    sar_increment: PositiveFloat = 0.2
    sar_maximum: PositiveFloat = 0.38
    range_period: PositiveInt = 15
    range_multiplier: PositiveFloat = 1.6
    macd_fast: PositiveInt = 15
    macd_slow: PositiveInt = 16
    macd_signal: PositiveInt = 21
    rsi_length: PositiveInt = 50
    rmi_length: PositiveInt = 15
    rmi_momentum: PositiveInt = 24
    rmi_oversold: float = 31.0
    rmi_overbought: float = 63.0
    scalp_length: PositiveInt = 6
    fast_ema_length: PositiveInt = 10
    medium_ema_length: PositiveInt = 120
    slow_ema_length: PositiveInt = 500
    pullback_lookback: PositiveInt = 7
    use_heikin_ashi: bool = True
    atr_pivot_period: PositiveInt = 2
    atr_factor: PositiveFloat = 4.0
    atr_period: PositiveInt = 1
    take_profit_long_pct: PositiveFloat = 0.9
    take_profit_short_pct: PositiveFloat = 0.9
    stop_loss_pct: PositiveFloat = 3.5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


@dataclass(frozen=True)
class _Values:
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class _Signals:
    long_entry: bool
    short_entry: bool
    close_long: bool
    close_short: bool


class _Ema:
    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None
        self.count = 0

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        self.count += 1
        return self.value


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class _Window:
    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.values.maxlen

    def update(self, value: float) -> None:
        self.values.append(value)

    def mean(self) -> float:
        return sum(self.values) / len(self.values)

    def stdev(self) -> float:
        mean = self.mean()
        return sqrt(sum((value - mean) ** 2 for value in self.values) / len(self.values))


class _Cross:
    def __init__(self) -> None:
        self.previous: float | None = None

    def update(self, value: float, threshold: float, upward: bool) -> bool:
        crossed = False
        if self.previous is not None:
            crossed = self.previous <= threshold < value if upward else self.previous >= threshold > value
        self.previous = value
        return crossed


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self._up = True
        self._ep: float | None = None
        self._af = start
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._previous_close is None:
            self._highs.append(high)
            self._lows.append(low)
            self._previous_close = close
            return None
        if self.value is None:
            self._up = close >= self._previous_close
            self.value = min(self._lows) if self._up else max(self._highs)
            self._ep = high if self._up else low
        else:
            assert self._ep is not None
            candidate = self.value + self._af * (self._ep - self.value)
            if self._up:
                candidate = min(candidate, *self._lows)
                if low < candidate:
                    self._up = False
                    candidate = self._ep
                    self._ep = low
                    self._af = self.start
                elif high > self._ep:
                    self._ep = high
                    self._af = min(self.maximum, self._af + self.increment)
            else:
                candidate = max(candidate, *self._highs)
                if high > candidate:
                    self._up = True
                    candidate = self._ep
                    self._ep = high
                    self._af = self.start
                elif low < self._ep:
                    self._ep = low
                    self._af = min(self.maximum, self._af + self.increment)
            self.value = candidate
        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close
        return self.value


class _SignalState:
    """Evaluate the original same-timeframe Pine signal graph one completed bar at a time."""

    def __init__(self, config: VitalikScalpeConfig) -> None:
        self.config = config
        self.previous: _Values | None = None
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self._tr = _Rma(int(config.adx_length))
        self._plus_dm = _Rma(int(config.adx_length))
        self._minus_dm = _Rma(int(config.adx_length))
        self._adx = _Rma(int(config.adx_length))
        self._sar = _ParabolicSar(float(config.sar_start), float(config.sar_increment), float(config.sar_maximum))
        self._volume = _Window(int(config.volume_length))
        self._range_abs = _Ema(int(config.range_period))
        self._range_smooth = _Ema(int(config.range_period) * 2 - 1)
        self._range_filter: float | None = None
        self._range_up = 0
        self._range_down = 0
        self._macd_fast = _Ema(int(config.macd_fast))
        self._macd_slow = _Ema(int(config.macd_slow))
        self._macd_signal = _Window(int(config.macd_signal))
        self._rsi_up = _Rma(int(config.rsi_length))
        self._rsi_down = _Rma(int(config.rsi_length))
        self._previous_rsi_source: float | None = None
        self._bb = _Window(10)
        self._rmi_up = _Ema(int(config.rmi_length))
        self._rmi_down = _Ema(int(config.rmi_length))
        self._rmi_cross_up = _Cross()
        self._rmi_cross_down = _Cross()
        self._ha_open: float | None = None
        self._fast_ema = _Ema(int(config.fast_ema_length))
        self._medium_ema = _Ema(int(config.medium_ema_length))
        self._slow_ema = _Ema(int(config.slow_ema_length))
        self._pac_close = _Ema(int(config.scalp_length))
        self._pac_low = _Ema(int(config.scalp_length))
        self._pac_high = _Ema(int(config.scalp_length))
        self._bars_since_below_pac: int | None = None
        self._bars_since_above_pac: int | None = None
        self._trade_direction = 0
        self._atr = _Rma(int(config.atr_period))
        self._center: float | None = None
        self._trailing_up: float | None = None
        self._trailing_down: float | None = None
        self._trend = 1
        self._top: float | None = None
        self._bottom: float | None = None

    def update(self, bar: _Values) -> _Signals | None:
        previous = self.previous
        self.highs.append(bar.high)
        self.lows.append(bar.low)
        self.closes.append(bar.close)
        adx_values = self._update_adx(bar, previous)
        sar = self._sar.update(bar.high, bar.low, bar.close)
        self._update_pivots()
        self._volume.update(bar.volume)
        volume_ready = self._volume.initialized
        volume_mean = self._volume.mean() if volume_ready else 0.0
        range_values = self._update_range(bar.open, previous.open if previous else None)
        macd_values = self._update_macd(bar.open)
        rsi = self._update_rsi((bar.high + bar.low + bar.close) / 3.0)
        bb_values = self._update_bollinger(bar.high)
        rmi = self._update_rmi(bar.close)
        scalp = self._update_scalp(bar)
        atr_trend, previous_atr_trend = self._update_atr_trend(bar, previous)
        self.previous = bar

        if rsi is None:
            return None
        long_adx = short_adx = False
        if adx_values is not None:
            plus_di, minus_di, adx = adx_values
            long_adx = plus_di > minus_di and adx > float(self.config.adx_threshold)
            short_adx = plus_di < minus_di and adx > float(self.config.adx_threshold)
        long_sar = sar is not None and sar < bar.close
        short_sar = sar is not None and sar > bar.close
        long_range = short_range = False
        if range_values is not None:
            range_up, range_down, upper_band, lower_band = range_values
            long_range = bar.high > upper_band and range_up > 0
            short_range = bar.low < lower_band and range_down > 0
        long_macd = short_macd = False
        if macd_values is not None:
            macd, macd_signal = macd_values
            long_macd = macd > macd_signal
            short_macd = macd < macd_signal
        long_rsi = rsi < 70.0
        short_rsi = rsi > 30.0
        volume_ok = bar.volume > volume_mean * float(self.config.volume_multiplier)
        long_rmi = short_rmi = False
        if rmi is not None:
            long_rmi = self._rmi_cross_up.update(rmi, float(self.config.rmi_oversold), True)
            short_rmi = self._rmi_cross_down.update(rmi, float(self.config.rmi_overbought), False)

        long_1 = self._top is not None and bar.close > self._top and long_adx and long_sar and long_range and long_macd and long_rsi
        short_1 = self._bottom is not None and bar.close < self._bottom and short_adx and short_sar and short_range and short_macd and short_rsi
        long_2 = bb_values is not None and bar.close > bb_values[0] and long_range and volume_ready and volume_ok and long_rsi
        short_2 = bb_values is not None and bar.close > bb_values[1] and short_range and volume_ready and volume_ok and short_rsi
        long_3 = long_rmi and long_adx and long_sar and long_rsi
        short_3 = short_rmi and short_adx and short_sar and short_rsi
        long_4 = scalp is not None and scalp[0] and long_adx and long_range and volume_ready and volume_ok and long_rsi
        short_4 = scalp is not None and scalp[1] and short_adx and short_range and volume_ready and volume_ok and short_rsi
        close_long = atr_trend is not None and previous_atr_trend == 1 and atr_trend == -1
        close_short = atr_trend is not None and previous_atr_trend == -1 and atr_trend == 1
        return _Signals(long_1 or long_2 or long_3 or long_4, short_1 or short_2 or short_3 or short_4, close_long, close_short)

    def _update_adx(self, bar: _Values, previous: _Values | None) -> tuple[float, float, float] | None:
        if previous is None:
            return None
        up = bar.high - previous.high
        down = previous.low - bar.low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(bar.high - bar.low, abs(bar.high - previous.close), abs(bar.low - previous.close))
        tr = self._tr.update(true_range)
        plus = self._plus_dm.update(plus_dm)
        minus = self._minus_dm.update(minus_dm)
        if tr is None or plus is None or minus is None or tr == 0.0:
            return None
        plus_di = 100.0 * plus / tr
        minus_di = 100.0 * minus / tr
        total = plus_di + minus_di
        adx = self._adx.update(100.0 * abs(plus_di - minus_di) / (total if total else 1.0))
        return None if adx is None else (plus_di, minus_di, adx)

    def _update_pivots(self) -> None:
        left = int(self.config.pivot_left)
        right = int(self.config.pivot_right)
        needed = left + right + 1
        if len(self.highs) < needed:
            return
        index = len(self.highs) - right - 1
        high = self.highs[index]
        low = self.lows[index]
        if high == max(self.highs[index - left : index + right + 1]):
            self._top = high
        if low == min(self.lows[index - left : index + right + 1]):
            self._bottom = low

    def _update_range(self, source: float, previous_source: float | None) -> tuple[int, int, float, float] | None:
        if previous_source is None:
            return None
        average_range = self._range_abs.update(abs(source - previous_source))
        smooth_range = self._range_smooth.update(average_range) * float(self.config.range_multiplier)
        previous_filter = source if self._range_filter is None else self._range_filter
        if source > previous_filter:
            current_filter = max(previous_filter, source - smooth_range)
        else:
            current_filter = min(previous_filter, source + smooth_range)
        if current_filter > previous_filter:
            self._range_up += 1
            self._range_down = 0
        elif current_filter < previous_filter:
            self._range_down += 1
            self._range_up = 0
        self._range_filter = current_filter
        if not self._range_abs.initialized or not self._range_smooth.initialized:
            return None
        return self._range_up, self._range_down, current_filter + smooth_range, current_filter - smooth_range

    def _update_macd(self, source: float) -> tuple[float, float] | None:
        macd = self._macd_fast.update(source) - self._macd_slow.update(source)
        self._macd_signal.update(macd)
        if not self._macd_fast.initialized or not self._macd_slow.initialized or not self._macd_signal.initialized:
            return None
        return macd, self._macd_signal.mean()

    def _update_rsi(self, source: float) -> float | None:
        if self._previous_rsi_source is None:
            self._previous_rsi_source = source
            return None
        change = source - self._previous_rsi_source
        self._previous_rsi_source = source
        up = self._rsi_up.update(max(change, 0.0))
        down = self._rsi_down.update(max(-change, 0.0))
        if up is None or down is None:
            return None
        return 100.0 if down == 0.0 else (0.0 if up == 0.0 else 100.0 - 100.0 / (1.0 + up / down))

    def _update_bollinger(self, source: float) -> tuple[float, float] | None:
        self._bb.update(source)
        if not self._bb.initialized:
            return None
        mean = self._bb.mean()
        deviation = self._bb.stdev()
        return mean + deviation, mean - deviation

    def _update_rmi(self, close: float) -> float | None:
        momentum = int(self.config.rmi_momentum)
        if len(self.closes) <= momentum:
            return None
        difference = close - self.closes[-momentum - 1]
        up = self._rmi_up.update(max(difference, 0.0))
        down = self._rmi_down.update(max(-difference, 0.0))
        if not self._rmi_up.initialized or not self._rmi_down.initialized:
            return None
        return 0.0 if down == 0.0 else 100.0 - 100.0 / (1.0 + up / down)

    def _update_scalp(self, bar: _Values) -> tuple[bool, bool] | None:
        ha_close = (bar.open + bar.high + bar.low + bar.close) / 4.0
        if self._ha_open is None:
            self._ha_open = (bar.open + bar.close) / 2.0
        else:
            self._ha_open = (self._ha_open + self._previous_ha_close) / 2.0
        ha_high = max(bar.high, self._ha_open, ha_close)
        ha_low = min(bar.low, self._ha_open, ha_close)
        self._previous_ha_close = ha_close
        if not self.config.use_heikin_ashi:
            self._ha_open, ha_high, ha_low, ha_close = bar.open, bar.high, bar.low, bar.close
        fast = self._fast_ema.update(ha_close)
        medium = self._medium_ema.update(ha_close)
        self._slow_ema.update(ha_close)
        pac_close = self._pac_close.update(ha_close)
        pac_low = self._pac_low.update(ha_low)
        pac_high = self._pac_high.update(ha_high)
        if ha_close < pac_close:
            self._bars_since_below_pac = 0
        elif self._bars_since_below_pac is not None:
            self._bars_since_below_pac += 1
        if ha_close > pac_close:
            self._bars_since_above_pac = 0
        elif self._bars_since_above_pac is not None:
            self._bars_since_above_pac += 1
        if not all((self._fast_ema.initialized, self._medium_ema.initialized, self._pac_close.initialized)):
            return None
        trend = 1 if fast > medium and pac_low > medium else (-1 if fast < medium and pac_high < medium else 0)
        buy = trend == 1 and self._ha_open < pac_high and ha_close > pac_high and self._bars_since_below_pac is not None and self._bars_since_below_pac <= int(self.config.pullback_lookback)
        sell = trend == -1 and self._ha_open > pac_low and ha_close < pac_low and self._bars_since_above_pac is not None and self._bars_since_above_pac <= int(self.config.pullback_lookback)
        previous_direction = self._trade_direction
        if self._trade_direction == 1 and ha_close < pac_close:
            self._trade_direction = 0
        elif self._trade_direction == -1 and ha_close > pac_close:
            self._trade_direction = 0
        elif self._trade_direction == 0 and buy:
            self._trade_direction = 1
        elif self._trade_direction == 0 and sell:
            self._trade_direction = -1
        return previous_direction == 0 and self._trade_direction == 1, previous_direction == 0 and self._trade_direction == -1

    def _update_atr_trend(self, bar: _Values, previous: _Values | None) -> tuple[int | None, int]:
        previous_trend = self._trend
        if previous is None:
            return None, previous_trend
        period = int(self.config.atr_pivot_period)
        if len(self.highs) >= period * 2 + 1:
            index = len(self.highs) - period - 1
            high = self.highs[index]
            low = self.lows[index]
            pivot: float | None = None
            if high == max(self.highs[index - period : index + period + 1]):
                pivot = high
            elif low == min(self.lows[index - period : index + period + 1]):
                pivot = low
            if pivot is not None:
                self._center = pivot if self._center is None else (self._center * 2.0 + pivot) / 3.0
        true_range = max(bar.high - bar.low, abs(bar.high - previous.close), abs(bar.low - previous.close))
        atr = self._atr.update(true_range)
        if self._center is None or atr is None:
            return None, previous_trend
        up = self._center - float(self.config.atr_factor) * atr
        down = self._center + float(self.config.atr_factor) * atr
        trailing_up = max(up, self._trailing_up) if self._trailing_up is not None and previous.close > self._trailing_up else up
        trailing_down = min(down, self._trailing_down) if self._trailing_down is not None and previous.close < self._trailing_down else down
        if self._trailing_down is not None and bar.close > self._trailing_down:
            self._trend = 1
        elif self._trailing_up is not None and bar.close < self._trailing_up:
            self._trend = -1
        self._trailing_up = trailing_up
        self._trailing_down = trailing_down
        return self._trend, previous_trend


def _exit_reason(side: OrderSide, entry: float, high: float, low: float, take_profit_pct: float, stop_loss_pct: float) -> str | None:
    """Return the first bar-level exit reason, with protective stops taking precedence.

    Levels are compared scaled by 100 so an exact boundary touch is not lost to float error.
    """
    if side == OrderSide.BUY:
        if low * 100.0 <= entry * (100.0 - stop_loss_pct):
            return "stop_loss"
        if high * 100.0 >= entry * (100.0 + take_profit_pct):
            return "take_profit"
    else:
        if high * 100.0 >= entry * (100.0 + stop_loss_pct):
            return "stop_loss"
        if low * 100.0 <= entry * (100.0 - take_profit_pct):
            return "take_profit"
    return None


class VitalikScalpe(Strategy):
    """Bar-based port of FMZ 376261 with its four OR-connected signal families.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source full-balance
    ``notional_fraction`` 1.0 maps to ``leverage 1 x order_fraction 1.0``). The source
    stop-loss / take-profit percentages are measured from the actual average fill
    (``avg_px_open``), so they survive restarts. A stop-loss hit, or a position without a
    strategy position record, cancels orders and latches reduce-only closes until flat
    with nothing pending. A reversal closes reduce-only first and opens the new side only
    in ``on_position_closed`` once the account is flat with no pending orders.
    """

    def __init__(self, config: VitalikScalpeConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(config)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(self.signal_bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        reason = None
        if in_position:
            entry = self._avg_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                reason = "stop_loss"
            else:
                side = OrderSide.BUY if is_long else OrderSide.SELL
                take_profit = float(self.config.take_profit_long_pct if is_long else self.config.take_profit_short_pct)
                reason = _exit_reason(side, entry, bar.high.as_double(), bar.low.as_double(), take_profit, float(self.config.stop_loss_pct))
        if self._exit_pending or reason == "stop_loss":
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            reason = None
        if signals is None or self._has_pending():
            return
        if reason == "take_profit" or (is_long and signals.close_long) or (is_short and signals.close_short):
            self.close_all_positions(iid, reduce_only=True)
            return

        side = None
        if signals.long_entry and not is_long:
            side = OrderSide.BUY
        elif signals.short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> _Signals | None:
        return self._signals.update(_Values(bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double()))

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _quantity(self, price: float):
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        args = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*args)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = _SignalState(self.config)
        self._exit_pending = False
        self._deferred_entry = None
