from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def trailing_offset_pct(
    profit_pct: float,
    low_profit_offset_pct: float,
    high_profit_offset_pct: float,
) -> float:
    """Return the Pine linear trailing offset, floored at the low-profit value."""
    slope = (high_profit_offset_pct - low_profit_offset_pct) / 9.5
    return max(slope * (profit_pct - 0.5) + low_profit_offset_pct, low_profit_offset_pct)


class _Ema:
    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else ((self.period - 1) * self.value + value) / self.period
        return self.value


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: list[float] = []

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) > self.period:
            self.values.pop(0)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period


class _T3:
    def __init__(self, period: int, factor: float) -> None:
        self.emas = [_Ema(period) for _ in range(6)]
        self.factor = factor
        self.value: float | None = None
        self.previous: float | None = None

    def update(self, source: float) -> None:
        value = source
        stages: list[float] = []
        for ema in self.emas:
            value = ema.update(value)
            stages.append(value)
        a = self.factor
        c1 = -(a**3)
        c2 = 3 * a * a + 3 * a**3
        c3 = -6 * a * a - 3 * a - 3 * a**3
        c4 = 1 + 3 * a + a**3 + 3 * a * a
        self.previous = self.value
        self.value = c1 * stages[5] + c2 * stages[4] + c3 * stages[3] + c4 * stages[2]


class _RangeFilter:
    def __init__(self, period: int, multiplier: float) -> None:
        self.first = _Ema(period)
        self.second = _Ema(period * 2 - 1)
        self.multiplier = multiplier
        self.previous_source: float | None = None
        self.filtered: float | None = None
        self.upward = 0
        self.downward = 0
        self.smooth_range: float | None = None

    def update(self, source: float) -> None:
        if self.previous_source is None:
            delta = 0.0
        else:
            delta = abs(source - self.previous_source)
        self.smooth_range = self.second.update(self.first.update(delta)) * self.multiplier
        previous_filter = source if self.filtered is None else self.filtered
        if source > previous_filter:
            current = max(previous_filter, source - self.smooth_range)
        else:
            current = min(previous_filter, source + self.smooth_range)
        if current > previous_filter:
            self.upward += 1
            self.downward = 0
        elif current < previous_filter:
            self.downward += 1
            self.upward = 0
        self.filtered = current
        self.previous_source = source


class _Adx:
    def __init__(self, period: int) -> None:
        self.period = period
        self.true_range = 0.0
        self.plus_movement = 0.0
        self.minus_movement = 0.0
        self.dx = _Sma(period)
        self.plus = 0.0
        self.minus = 0.0
        self.value: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        previous_close = close if self.previous_close is None else self.previous_close
        previous_high = high if self.previous_high is None else self.previous_high
        previous_low = low if self.previous_low is None else self.previous_low
        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        plus = max(high - previous_high, 0.0) if high - previous_high > previous_low - low else 0.0
        minus = max(previous_low - low, 0.0) if previous_low - low > high - previous_high else 0.0
        self.true_range += true_range - self.true_range / self.period
        self.plus_movement += plus - self.plus_movement / self.period
        self.minus_movement += minus - self.minus_movement / self.period
        if self.true_range > 0.0:
            self.plus = self.plus_movement / self.true_range * 100.0
            self.minus = self.minus_movement / self.true_range * 100.0
        denominator = self.plus + self.minus
        self.value = self.dx.update(abs(self.plus - self.minus) / denominator * 100.0 if denominator else 0.0)
        self.previous_high, self.previous_low, self.previous_close = high, low, close


class _Rsi:
    def __init__(self, period: int) -> None:
        self.up = _Rma(period)
        self.down = _Rma(period)
        self.previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        change = 0.0 if self.previous_close is None else close - self.previous_close
        up = self.up.update(max(change, 0.0))
        down = self.down.update(max(-change, 0.0))
        self.value = 100.0 if down == 0.0 else 0.0 if up == 0.0 else 100.0 - 100.0 / (1.0 + up / down)
        self.previous_close = close


class _MacdHistogram:
    def __init__(self, fast: int, slow: int, signal: int, simple: bool) -> None:
        average = _Sma if simple else _Ema
        self.fast = average(fast)
        self.slow = average(slow)
        self.signal = average(signal)
        self.value: float | None = None

    def update(self, source: float) -> None:
        fast = self.fast.update(source)
        slow = self.slow.update(source)
        if fast is None or slow is None:
            return
        line = fast - slow
        signal = self.signal.update(line)
        self.value = None if signal is None else line - signal


class _ParabolicSar:
    """Replicate the custom SAR state machine embedded in the FMZ source."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.position = 1
        self.value: float | None = None
        self.extreme: float | None = None
        self.acceleration = start
        self.previous_high: float | None = None
        self.previous_low: float | None = None

    def update(self, high: float, low: float) -> None:
        if self.previous_high is None or self.previous_low is None:
            self.previous_high, self.previous_low = high, low
            return
        if self.value is None:
            self.value = min(low, self.previous_low)
            self.extreme = max(high, self.previous_high)
            self.previous_high, self.previous_low = high, low
            return
        assert self.extreme is not None
        new_extreme = max(high, self.extreme) if self.position == 1 else min(low, self.extreme)
        new_acceleration = (
            min(self.maximum, self.acceleration + self.increment)
            if new_extreme != self.extreme
            else self.acceleration
        )
        if self.position == 1:
            candidate = self.value + self.acceleration * (new_extreme - self.value)
            if candidate <= low:
                self.value, self.extreme, self.acceleration = candidate, new_extreme, new_acceleration
            elif low >= self.value:
                self.value, self.extreme, self.acceleration = low, new_extreme, new_acceleration
            else:
                self.position = -1
                self.value = max(high, self.extreme)
                self.extreme = min(low, self.previous_low)
                self.acceleration = self.start
        else:
            candidate = self.value - self.acceleration * (self.value - new_extreme)
            if candidate >= high:
                self.value, self.extreme, self.acceleration = candidate, new_extreme, new_acceleration
            elif high <= self.value:
                self.value, self.extreme, self.acceleration = high, new_extreme, new_acceleration
            else:
                self.position = 1
                self.value = min(low, self.extreme)
                self.extreme = max(high, self.previous_high)
                self.acceleration = self.start
        self.previous_high, self.previous_low = high, low


@dataclass(frozen=True)
class SignalSnapshot:
    """Bar result: entry booleans followed by long and short exit booleans."""

    long_entry: bool
    short_entry: bool
    long_exit: bool
    short_exit: bool


class _SignalEngine:
    def __init__(self, config: RepanochaQuantitativeTradingStrategyConfig) -> None:
        self.t3 = _T3(int(config.t3_length), float(config.t3_factor))
        self.range = _RangeFilter(int(config.range_period), float(config.range_multiplier))
        self.adx = _Adx(int(config.adx_length))
        self.sar = _ParabolicSar(float(config.sar_start), float(config.sar_increment), float(config.sar_maximum))
        self.rsi = _Rsi(int(config.rsi_length))
        self.macd = _MacdHistogram(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
            config.macd_simple_ma,
        )
        self.config = config
        self.bars = 0

    def update(self, high: float, low: float, close: float) -> SignalSnapshot | None:
        source = (high + low + close) / 3.0
        self.t3.update(source)
        self.range.update(source)
        self.adx.update(high, low, close)
        self.sar.update(high, low)
        self.rsi.update(close)
        self.macd.update(source)
        self.bars += 1
        if (
            self.bars < int(self.config.minimum_signal_bars)
            or self.t3.previous is None
            or self.range.filtered is None
            or self.range.smooth_range is None
            or self.adx.value is None
            or self.sar.value is None
            or self.rsi.value is None
            or self.macd.value is None
        ):
            return None
        upper = self.range.filtered + self.range.smooth_range
        lower = self.range.filtered - self.range.smooth_range
        adx_bullish = self.adx.plus > self.adx.minus and self.adx.value > self.config.adx_threshold
        adx_bearish = self.adx.plus < self.adx.minus and self.adx.value > self.config.adx_threshold
        rising = self.t3.value is not None and self.t3.value > self.t3.previous
        falling = self.t3.value is not None and self.t3.value < self.t3.previous
        long_entry = (
            high > upper
            and self.range.upward > 0
            and not adx_bearish
            and self.sar.value < close
            and rising
            and self.rsi.value > self.config.rsi_center_line
            and self.macd.value > 0.0
        )
        short_entry = (
            low < lower
            and self.range.downward > 0
            and not adx_bullish
            and self.sar.value > close
            and falling
            and self.rsi.value < self.config.rsi_center_line
            and self.macd.value < 0.0
        )
        long_exit = low < upper and self.range.downward > 0 and adx_bullish and self.sar.value > close and falling
        short_exit = high > lower and self.range.upward > 0 and adx_bearish and self.sar.value < close and rising
        return SignalSnapshot(long_entry, short_entry, long_exit, short_exit)


class RepanochaQuantitativeTradingStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    t3_length: PositiveInt = 3
    t3_factor: PositiveFloat = 0.4
    range_period: PositiveInt = 23
    range_multiplier: PositiveFloat = 1.5
    adx_length: PositiveInt = 12
    adx_threshold: PositiveFloat = 8.0
    sar_start: PositiveFloat = 0.07
    sar_increment: PositiveFloat = 0.05
    sar_maximum: PositiveFloat = 0.15
    rsi_length: PositiveInt = 14
    rsi_center_line: PositiveFloat = 52.0
    macd_fast_length: PositiveInt = 10
    macd_slow_length: PositiveInt = 19
    macd_signal_length: PositiveInt = 9
    macd_simple_ma: bool = False
    trailing_activation_pct: PositiveFloat = 0.5
    trailing_low_profit_offset_pct: PositiveFloat = 0.25
    trailing_high_profit_offset_pct: PositiveFloat = 1.0
    anti_liquidation_activation_pct: PositiveFloat = 2.0
    stop_loss_enabled: bool = False
    stop_loss_pct: PositiveFloat = 3.0
    ticks_correction: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    notional_fraction: PositiveFloat = 1.0
    maximum_entries: PositiveInt = 100
    minimum_signal_bars: PositiveInt = 45
    warmup_days: PositiveInt = 120


class RepanochaQuantitativeTradingStrategy(Strategy):
    """Daily bar port of FMZ RePaNoCHa V4 entry and risk-management logic."""

    def __init__(self, config: RepanochaQuantitativeTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        if not config.allow_long and not config.allow_short:
            raise ValueError("allow_long and allow_short cannot both be false")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(config)
        self._entry_price: float | None = None
        self._best_price: float | None = None
        self._entry_count = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, execute=True)

    def _advance(self, bar: Bar, execute: bool) -> None:
        high, low, close = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        signal = self._signals.update(high, low, close)
        if not execute or signal is None or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._risk_exit(high, low, is_long) or (is_long and signal.long_exit) or (is_short and signal.short_exit):
                self._close_position()
                return
        if signal.long_entry and self.config.allow_long:
            if is_short:
                self._close_position()
            self._enter(OrderSide.BUY, close)
        elif signal.short_entry and self.config.allow_short:
            if is_long:
                self._close_position()
            self._enter(OrderSide.SELL, close)

    def _risk_exit(self, high: float, low: float, is_long: bool) -> bool:
        if self._entry_price is None:
            return False
        self._best_price = (
            max(self._best_price or high, high) if is_long else min(self._best_price or low, low)
        )
        favorable = (
            (self._best_price - self._entry_price) / self._entry_price * 100.0
            if is_long
            else (self._entry_price - self._best_price) / self._entry_price * 100.0
        )
        if self.config.stop_loss_enabled:
            stop = float(self.config.stop_loss_pct) / 100.0
            if (is_long and low <= self._entry_price * (1.0 - stop)) or (
                not is_long and high >= self._entry_price * (1.0 + stop)
            ):
                return True
        if favorable < self.config.trailing_activation_pct:
            return False
        offset = trailing_offset_pct(
            favorable,
            float(self.config.trailing_low_profit_offset_pct),
            float(self.config.trailing_high_profit_offset_pct),
        )
        offset *= float(self.config.ticks_correction) / 100.0
        trail = self._best_price * (1.0 - offset) if is_long else self._best_price * (1.0 + offset)
        return low <= trail if is_long else high >= trail

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._entry_count >= int(self.config.maximum_entries):
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        self._best_price = price
        self._entry_count += 1

    def _quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * float(self.config.notional_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = None
        self._best_price = None
        self._entry_count = 0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
