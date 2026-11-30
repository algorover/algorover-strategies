from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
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
class Candle:
    """Store the numeric fields needed by the source signal."""

    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class TradeLevels:
    """Describe one source entry and its fixed exit levels."""

    side: int
    stop: float
    take_profit: float


@dataclass(frozen=True)
class OpenLeg:
    """Track one pyramided source entry and its exit levels."""

    side: int
    quantity: float
    stop: float
    take_profit: float


class RollingZScore:
    """Calculate Pine-compatible population-standard-deviation Z-scores."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self._values: list[float] = []

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) > self.length:
            self._values.pop(0)
        if len(self._values) < self.length:
            return None
        mean = sum(self._values) / self.length
        variance = sum((item - mean) ** 2 for item in self._values) / self.length
        deviation = sqrt(variance)
        if deviation == 0.0:
            return None
        return (value - mean) / deviation

    def reset(self) -> None:
        self._values.clear()


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = ((self.length - 1) * self.value + true_range) / self.length
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class SourceSignal:
    """Evaluate the confirmed-bar FMZ signal and fixed exit prices."""

    VALID_SOURCES = {"Volume", "Body size", "Any", "All"}

    def __init__(
        self,
        *,
        zscore_length: int,
        z1: float,
        source: str,
        atr_length: int,
        atr_multiplier: float,
        risk_reward: float,
    ) -> None:
        if source not in self.VALID_SOURCES:
            raise ValueError(f"Unsupported source: {source}")
        self.z1 = z1
        self.source = source
        self.atr_multiplier = atr_multiplier
        self.risk_reward = risk_reward
        self.volume_zscore = RollingZScore(zscore_length)
        self.body_zscore = RollingZScore(zscore_length)
        self.atr = WilderAtr(atr_length)
        self.previous: Candle | None = None

    def update(self, candle: Candle) -> TradeLevels | None:
        volume_z = self.volume_zscore.update(candle.volume)
        body_z = self.body_zscore.update(abs(candle.close - candle.open))
        atr = self.atr.update(candle.high, candle.low, candle.close)
        previous = self.previous
        self.previous = candle
        zscore = self._select_zscore(volume_z, body_z)
        if previous is None or zscore is None or atr is None or zscore < self.z1:
            return None

        green = candle.close >= candle.open
        red = candle.close < candle.open
        previous_green = previous.close >= previous.open
        previous_red = previous.close < previous.open
        if previous_red and candle.low < previous.low and green:
            wick_stop = min(previous.low, candle.low)
            return TradeLevels(
                side=1,
                stop=max(wick_stop, candle.close - atr * self.atr_multiplier),
                take_profit=candle.close + (candle.close - wick_stop) * self.risk_reward,
            )
        if previous_green and candle.high > previous.high and red:
            wick_stop = max(previous.high, candle.high)
            return TradeLevels(
                side=-1,
                stop=min(wick_stop, candle.close + atr * self.atr_multiplier),
                take_profit=candle.close - (wick_stop - candle.close) * self.risk_reward,
            )
        return None

    def _select_zscore(self, volume: float | None, body: float | None) -> float | None:
        if self.source == "Volume":
            return volume
        if self.source == "Body size":
            return body
        if volume is None or body is None:
            return None
        return max(volume, body) if self.source == "Any" else min(volume, body)

    def reset(self) -> None:
        self.volume_zscore.reset()
        self.body_zscore.reset()
        self.atr.reset()
        self.previous = None


def exit_hit(leg: OpenLeg, candle: Candle) -> bool:
    """Return whether either fixed source exit was crossed during the bar."""
    if leg.side == 1:
        return candle.low <= leg.stop or candle.high >= leg.take_profit
    return candle.high >= leg.stop or candle.low <= leg.take_profit


def apply_entry_levels(
    legs: list[OpenLeg],
    levels: TradeLevels,
    quantity: float,
) -> list[OpenLeg]:
    """Apply Pine's shared entry ID by refreshing exits for all same-side legs."""
    matching = [leg for leg in legs if leg.side == levels.side]
    refreshed = [
        OpenLeg(
            side=leg.side,
            quantity=leg.quantity,
            stop=levels.stop,
            take_profit=levels.take_profit,
        )
        for leg in matching
    ]
    refreshed.append(
        OpenLeg(
            side=levels.side,
            quantity=quantity,
            stop=levels.stop,
            take_profit=levels.take_profit,
        ),
    )
    return refreshed


class ZScoreMomentumAtrConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults from FMZ 482829."""

    instrument_id: InstrumentId
    bar_type: BarType
    risk_reward: PositiveFloat = 2.0
    zscore_length: PositiveInt = 20
    z1: PositiveFloat = 1.5
    z2: PositiveFloat = 2.5
    source: str = "Volume"
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    order_cash: PositiveFloat = 200.0
    max_entries: PositiveInt = 3
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1


class ZScoreMomentumAtrStrategy(Strategy):
    """Trade confirmed reversal candles with Z-score and ATR risk controls."""

    def __init__(self, config: ZScoreMomentumAtrConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = SourceSignal(
            zscore_length=config.zscore_length,
            z1=config.z1,
            source=config.source,
            atr_length=config.atr_length,
            atr_multiplier=config.atr_multiplier,
            risk_reward=config.risk_reward,
        )
        self.open_legs: list[OpenLeg] = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        candle = Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )
        if allow_orders:
            self._close_triggered_legs(candle)
        levels = self.signal.update(candle)
        if not allow_orders or levels is None:
            return
        self._enter(levels, candle.close)

    def _close_triggered_legs(self, candle: Candle) -> None:
        retained: list[OpenLeg] = []
        for leg in self.open_legs:
            if exit_hit(leg, candle):
                self._submit_market_order(-leg.side, leg.quantity)
            else:
                retained.append(leg)
        self.open_legs = retained

    def _enter(self, levels: TradeLevels, close: float) -> None:
        opposing = [leg for leg in self.open_legs if leg.side != levels.side]
        matching = [leg for leg in self.open_legs if leg.side == levels.side]
        if not opposing and len(matching) >= self.config.max_entries:
            return
        raw_quantity = self.config.order_cash / close
        reversal_quantity = raw_quantity + sum(leg.quantity for leg in opposing)
        self._submit_market_order(levels.side, reversal_quantity)
        self.open_legs = apply_entry_levels(self.open_legs, levels, raw_quantity)

    def _submit_market_order(self, side: int, raw_quantity: float) -> None:
        """Submit one entry, reversal, or bar-triggered exit market order."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self.open_legs.clear()
