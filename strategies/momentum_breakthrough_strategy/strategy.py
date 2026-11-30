from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RollingSma:
    """Maintain a simple moving average that is defined on a full window."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Append one value and return the full-window average when ready."""
        self.values.append(value)
        if len(self.values) != self.values.maxlen:
            return None
        return sum(self.values) / len(self.values)


class PineRma:
    """Reproduce Pine RMA with an SMA seed followed by Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Ignore undefined inputs and return the current RMA when initialized."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) != self.period:
                return None
            self.value = sum(self.seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineCci:
    """Calculate Pine CCI from the close series used by the FMZ source."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Return CCI after the source window is full."""
        self.values.append(value)
        if len(self.values) != self.values.maxlen:
            return None
        mean = sum(self.values) / len(self.values)
        deviation = sum(abs(item - mean) for item in self.values) / len(self.values)
        if deviation == 0.0:
            return 0.0
        return (value - mean) / (0.015 * deviation)


class PineDmi:
    """Calculate the source DM values, directional indices, and ADX."""

    def __init__(self, dmi_period: int, adx_period: int) -> None:
        self.true_range = PineRma(dmi_period)
        self.plus_dm = PineRma(dmi_period)
        self.minus_dm = PineRma(dmi_period)
        self.adx = PineRma(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.last_plus: float | None = None
        self.last_minus: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        """Return ``(plus_di, minus_di, adx)`` after both RMAs initialize."""
        if self.previous_close is None:
            self.previous_high = high
            self.previous_low = low
            self.previous_close = close
            return None
        up = high - self.previous_high  # type: ignore[operator]
        down = self.previous_low - low  # type: ignore[operator]
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        smoothed_tr = self.true_range.update(true_range)
        smoothed_plus = self.plus_dm.update(plus_dm)
        smoothed_minus = self.minus_dm.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_tr is None or smoothed_plus is None or smoothed_minus is None or smoothed_tr == 0.0:
            return None
        self.last_plus = 100.0 * smoothed_plus / smoothed_tr
        self.last_minus = 100.0 * smoothed_minus / smoothed_tr
        total = self.last_plus + self.last_minus
        ratio = abs(self.last_plus - self.last_minus) / (1.0 if total == 0.0 else total)
        adx = self.adx.update(ratio)
        if adx is None:
            return None
        return self.last_plus, self.last_minus, 100.0 * adx


class ParabolicSar:
    """Maintain completed-bar Parabolic SAR state with Pine source parameters."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.value: float | None = None
        self.extreme: float | None = None
        self.acceleration = start
        self.uptrend: bool | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the next SAR value after updating one completed bar."""
        if self.previous_close is None:
            self.previous_high = high
            self.previous_low = low
            self.previous_close = close
            return None
        if self.value is None:
            self.uptrend = close > self.previous_close
            self.extreme = high if self.uptrend else low
            self.value = self.previous_low if self.uptrend else self.previous_high
        else:
            candidate = self.value + self.acceleration * (self.extreme - self.value)  # type: ignore[operator]
            if self.uptrend:
                candidate = min(candidate, self.previous_low)  # type: ignore[arg-type]
                if low < candidate:
                    self.uptrend = False
                    candidate = self.extreme  # type: ignore[assignment]
                    self.extreme = low
                    self.acceleration = self.start
                elif high > self.extreme:  # type: ignore[operator]
                    self.extreme = high
                    self.acceleration = min(self.acceleration + self.increment, self.maximum)
            else:
                candidate = max(candidate, self.previous_high)  # type: ignore[arg-type]
                if high > candidate:
                    self.uptrend = True
                    candidate = self.extreme  # type: ignore[assignment]
                    self.extreme = high
                    self.acceleration = self.start
                elif low < self.extreme:  # type: ignore[operator]
                    self.extreme = low
                    self.acceleration = min(self.acceleration + self.increment, self.maximum)
            self.value = candidate
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        return self.value


@dataclass(frozen=True)
class SignalSnapshot:
    """Completed-bar result returned as independent ``long`` and ``short`` flags."""

    long: bool
    short: bool


class MomentumBreakthroughSignalEngine:
    """Evaluate the source SMA, CCI, SAR, DMI, and ADX conditions."""

    def __init__(
        self,
        sma_fast_period: int,
        sma_mid_fast_period: int,
        sma_mid_slow_period: int,
        sma_slow_period: int,
        cci_period: int,
        cci_threshold: float,
        psar_start: float,
        psar_increment: float,
        psar_maximum: float,
        dmi_period: int,
        adx_period: int,
        directional_threshold: float,
        adx_threshold: float,
    ) -> None:
        self.sma_fast = RollingSma(sma_fast_period)
        self.sma_mid_fast = RollingSma(sma_mid_fast_period)
        self.sma_mid_slow = RollingSma(sma_mid_slow_period)
        self.sma_slow = RollingSma(sma_slow_period)
        self.cci = PineCci(cci_period)
        self.sar = ParabolicSar(psar_start, psar_increment, psar_maximum)
        self.dmi = PineDmi(dmi_period, adx_period)
        self.cci_threshold = cci_threshold
        self.directional_threshold = directional_threshold
        self.adx_threshold = adx_threshold

    def update(self, high: float, low: float, close: float) -> SignalSnapshot:
        """Consume one completed bar and preserve the source's unusual direction."""
        fast = self.sma_fast.update(close)
        mid_fast = self.sma_mid_fast.update(close)
        mid_slow = self.sma_mid_slow.update(close)
        slow = self.sma_slow.update(close)
        cci = self.cci.update(close)
        sar = self.sar.update(high, low, close)
        dmi = self.dmi.update(high, low, close)
        if None in (fast, mid_fast, mid_slow, slow, cci, sar) or dmi is None:
            return SignalSnapshot(False, False)
        plus, minus, adx = dmi
        long = (
            slow > mid_slow > mid_fast > fast  # type: ignore[operator]
            and cci < -self.cci_threshold  # type: ignore[operator]
            and sar > close  # type: ignore[operator]
            and plus < self.directional_threshold
            and adx > self.adx_threshold
        )
        short = (
            slow < mid_slow < mid_fast < fast  # type: ignore[operator]
            and cci > self.cci_threshold  # type: ignore[operator]
            and sar < close  # type: ignore[operator]
            and minus < self.directional_threshold
            and adx > self.adx_threshold
        )
        return SignalSnapshot(long, short)


class MomentumBreakthroughStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults of FMZ strategy 432894."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast_period: PositiveInt = 5
    sma_mid_fast_period: PositiveInt = 10
    sma_mid_slow_period: PositiveInt = 20
    sma_slow_period: PositiveInt = 40
    cci_period: PositiveInt = 20
    cci_threshold: PositiveFloat = 100.0
    psar_start: PositiveFloat = 0.01
    psar_increment: PositiveFloat = 0.01
    psar_maximum: PositiveFloat = 0.2
    dmi_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    directional_threshold: PositiveFloat = 10.0
    adx_threshold: PositiveFloat = 20.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class MomentumBreakthroughStrategy(Strategy):
    """Three-minute bar migration of the FMZ bidirectional order strategy."""

    def __init__(self, config: MomentumBreakthroughStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 3 * 60:
            raise ValueError("bar_type must use the source three-minute timeframe")
        periods = (
            config.sma_fast_period,
            config.sma_mid_fast_period,
            config.sma_mid_slow_period,
            config.sma_slow_period,
        )
        if periods != tuple(sorted(periods)) or len(set(periods)) != len(periods):
            raise ValueError("SMA periods must be strictly increasing")
        if config.psar_start > config.psar_maximum or config.psar_increment > config.psar_maximum:
            raise ValueError("PSAR start and increment must not exceed its maximum")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()

    def _new_signal_engine(self) -> MomentumBreakthroughSignalEngine:
        """Build a fresh pure signal engine from the immutable strategy config."""
        return MomentumBreakthroughSignalEngine(
            self.config.sma_fast_period,
            self.config.sma_mid_fast_period,
            self.config.sma_mid_slow_period,
            self.config.sma_slow_period,
            self.config.cci_period,
            self.config.cci_threshold,
            self.config.psar_start,
            self.config.psar_increment,
            self.config.psar_maximum,
            self.config.dmi_period,
            self.config.adx_period,
            self.config.directional_threshold,
            self.config.adx_threshold,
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

    def _update_signals(self, bar: Bar) -> SignalSnapshot:
        """Convert a Nautilus bar into the signal engine's primitive inputs."""
        return self.signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def _submit_source_order(self, side: OrderSide) -> None:
        """Submit one fixed-size market order for each qualifying source bar."""
        if self.instrument is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=self.instrument.make_qty(self.config.order_quantity),
            reduce_only=False,
        )
        self.submit_order(order)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        snapshot = self._update_signals(bar)
        if snapshot.long:
            self._submit_source_order(OrderSide.BUY)
        if snapshot.short:
            self._submit_source_order(OrderSide.SELL)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
