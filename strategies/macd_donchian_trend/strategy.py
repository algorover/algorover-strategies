from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Sma:
    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)


class _Ema:
    """EMA seeded by an SMA, matching the source indicator warm-up."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        alpha = 2.0 / (self._period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _Rma:
    """Wilder moving average used by Pine ATR."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        self.value = ((self._period - 1) * self.value + value) / self._period
        return self.value


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int, oscillator_ma: str, signal_ma: str) -> None:
        average = {"EMA": _Ema, "SMA": _Sma}
        try:
            self._fast = average[oscillator_ma](fast)
            self._slow = average[oscillator_ma](slow)
            self._signal = average[signal_ma](signal)
        except KeyError as exc:
            raise ValueError("Moving-average types must be EMA or SMA") from exc
        self.macd: float | None = None
        self.signal: float | None = None

    def update(self, value: float) -> tuple[float, float, float] | None:
        fast = self._fast.update(value)
        slow = self._slow.update(value)
        if fast is None or slow is None:
            return None
        self.macd = fast - slow
        self.signal = self._signal.update(self.macd)
        if self.signal is None:
            return None
        return self.macd, self.signal, self.macd - self.signal


@dataclass(frozen=True)
class _SignalState:
    upper: float
    lower: float
    atr: float
    macd: float
    signal: float
    histogram: float
    bullish_cross: bool
    bearish_cross: bool

    @property
    def long_entry(self) -> bool:
        return self.macd > self.signal and bool(self.macd) and self.signal > self.histogram

    @property
    def short_entry(self) -> bool:
        return self.signal > self.macd and bool(self.macd) and self.signal < self.histogram

    @property
    def close_long(self) -> bool:
        return self.bearish_cross and self.signal > self.macd and bool(self.macd) and self.signal < self.histogram

    @property
    def close_short(self) -> bool:
        return self.bullish_cross and self.macd > self.signal and bool(self.macd) and self.signal > self.histogram


class _SignalEngine:
    """Compute source signals while excluding the current bar from Donchian bands."""

    def __init__(
        self,
        fast: int,
        slow: int,
        signal: int,
        upper_period: int,
        lower_period: int,
        atr_period: int,
        oscillator_ma: str = "EMA",
        signal_ma: str = "EMA",
    ) -> None:
        self._macd = _Macd(fast, slow, signal, oscillator_ma, signal_ma)
        self._atr = _Rma(atr_period)
        self._highs: deque[float] = deque(maxlen=upper_period)
        self._lows: deque[float] = deque(maxlen=lower_period)
        self._previous_close: float | None = None
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None

    def update(self, high: float, low: float, close: float) -> _SignalState | None:
        upper = max(self._highs) if len(self._highs) == self._highs.maxlen else None
        lower = min(self._lows) if len(self._lows) == self._lows.maxlen else None
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        atr = self._atr.update(true_range)
        macd_values = self._macd.update(close)
        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close
        if upper is None or lower is None or atr is None or macd_values is None:
            return None
        macd, signal, histogram = macd_values
        bullish_cross = (
            self._previous_macd is not None
            and self._previous_signal is not None
            and macd > signal
            and self._previous_macd <= self._previous_signal
        )
        bearish_cross = (
            self._previous_macd is not None
            and self._previous_signal is not None
            and signal > macd
            and self._previous_signal <= self._previous_macd
        )
        self._previous_macd = macd
        self._previous_signal = signal
        return _SignalState(
            upper=upper,
            lower=lower,
            atr=atr,
            macd=macd,
            signal=signal,
            histogram=histogram,
            bullish_cross=bullish_cross,
            bearish_cross=bearish_cross,
        )


class MacdDonchianTrendConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    oscillator_ma_type: str = "EMA"
    signal_ma_type: str = "EMA"
    donchian_upper_period: PositiveInt = 50
    donchian_lower_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    risk_per_trade: PositiveFloat = 0.01
    sizing_atr_multiplier: PositiveFloat = 2.0
    stop_atr_multiplier: PositiveFloat = 4.0
    sizing_capital: PositiveFloat = 50000.0
    max_entries: PositiveInt = 3
    warmup_days: PositiveInt = 3


class MacdDonchianTrend(Strategy):
    """MACD-confirmed Donchian breakout with ATR sizing and protective stops.

    FMZ strategy 432185 uses one-hour bars. Donchian bands use completed prior
    bars, entries may pyramid three times, and opposite MACD crosses close the
    active side when the source's histogram relation also holds.
    """

    def __init__(self, config: MacdDonchianTrendConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.risk_per_trade > 1.0:
            raise ValueError("risk_per_trade must be at most 1")
        self.instrument: Instrument | None = None
        self._signals = self._new_signal_engine()
        self._stop_price: float | None = None
        self._entry_count = 0

    def _new_signal_engine(self) -> _SignalEngine:
        return _SignalEngine(
            fast=int(self.config.fast_period),
            slow=int(self.config.slow_period),
            signal=int(self.config.signal_period),
            upper_period=int(self.config.donchian_upper_period),
            lower_period=int(self.config.donchian_lower_period),
            atr_period=int(self.config.atr_period),
            oscillator_ma=self.config.oscillator_ma_type,
            signal_ma=self.config.signal_ma_type,
        )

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        if state is None:
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        pending = self._has_pending()
        if not is_long and not is_short and not pending:
            self._entry_count = 0
            self._stop_price = None

        stopped = (
            is_long and self._stop_price is not None and bar.low.as_double() <= self._stop_price
        ) or (
            is_short and self._stop_price is not None and bar.high.as_double() >= self._stop_price
        )
        reversed_signal = (is_long and state.close_long) or (is_short and state.close_short)
        if stopped or reversed_signal:
            self.close_all_positions(instrument_id, reduce_only=True)
            self._entry_count = 0
            self._stop_price = None
            is_long = is_short = False

        if self._has_pending():
            return
        close = bar.close.as_double()
        if close > state.upper and state.long_entry and not is_short:
            self._enter(OrderSide.BUY, close, state.atr)
        elif close < state.lower and state.short_entry and not is_long:
            self._enter(OrderSide.SELL, close, state.atr)

    def _advance(self, bar: Bar) -> _SignalState | None:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        if self._entry_count >= self.config.max_entries:
            return
        quantity = self._quantity(atr)
        if quantity is None:
            return
        stop_distance = float(self.config.stop_atr_multiplier) * atr
        self._stop_price = close - stop_distance if side == OrderSide.BUY else close + stop_distance
        self._entry_count += 1
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, atr: float):
        assert self.instrument is not None
        denominator = float(self.config.sizing_atr_multiplier) * atr
        if denominator <= 0.0:
            return None
        raw = float(self.config.risk_per_trade) * float(self.config.sizing_capital) / denominator
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = self._new_signal_engine()
        self._stop_price = None
        self._entry_count = 0
