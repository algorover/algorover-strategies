from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAverage:
    """Calculate Pine rma values using an SMA seed followed by Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _ParabolicSar:
    """Calculate PSAR with the source start, increment, and maximum values."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self._up = True
        self._extreme: float | None = None
        self._acceleration = start
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) < 2:
            return None

        first_trend_bar = self.value is None
        if self.value is None:
            self._up = close > self._closes[-2]
            self.value = self._lows[-2] if self._up else self._highs[-2]
            self._extreme = high if self._up else low
            self._acceleration = self.start

        assert self._extreme is not None
        candidate = self.value + self._acceleration * (self._extreme - self.value)
        if self._up:
            if low < candidate:
                self._up = False
                candidate = self._extreme
                self._extreme = low
                self._acceleration = self.start
            elif high > self._extreme:
                self._extreme = high
                self._acceleration = min(self.maximum, self._acceleration + self.increment)
        else:
            if high > candidate:
                self._up = True
                candidate = self._extreme
                self._extreme = high
                self._acceleration = self.start
            elif low < self._extreme:
                self._extreme = low
                self._acceleration = min(self.maximum, self._acceleration + self.increment)

        if not first_trend_bar:
            if self._up:
                candidate = min(candidate, *self._lows[-3:-1])
            else:
                candidate = max(candidate, *self._highs[-3:-1])
        self.value = candidate
        if len(self._highs) > 3:
            self._highs.pop(0)
            self._lows.pop(0)
            self._closes.pop(0)
        return self.value

    def reset(self) -> None:
        self.value = None
        self._up = True
        self._extreme = None
        self._acceleration = self.start
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()


class _SignalSchedule:
    """Convert condition levels into rising entries and three-bar delayed exits."""

    def __init__(self) -> None:
        self._previous_long = False
        self._previous_short = False
        self._long_entries: deque[bool] = deque([False, False, False], maxlen=3)
        self._short_entries: deque[bool] = deque([False, False, False], maxlen=3)

    def update(self, long_condition: bool, short_condition: bool) -> tuple[bool, bool, bool, bool]:
        long_close = self._long_entries[0]
        short_close = self._short_entries[0]
        long_entry = long_condition and not self._previous_long
        short_entry = short_condition and not self._previous_short
        self._previous_long = long_condition
        self._previous_short = short_condition
        self._long_entries.append(long_entry)
        self._short_entries.append(short_entry)
        return long_entry, short_entry, long_close, short_close

    def reset(self) -> None:
        self._previous_long = False
        self._previous_short = False
        self._long_entries = deque([False, False, False], maxlen=3)
        self._short_entries = deque([False, False, False], maxlen=3)


class _SignalEngine:
    """Return entry edges and delayed exits from the FMZ indicator combination."""

    def __init__(
        self,
        psar_start: float,
        psar_increment: float,
        psar_maximum: float,
        adx_smoothing: int,
        di_length: int,
        bb_length: int,
        bb_multiplier: float,
        rsi_length: int,
        adx_ceiling: float,
    ) -> None:
        self.psar = _ParabolicSar(psar_start, psar_increment, psar_maximum)
        self.adx_smoothing = adx_smoothing
        self.di_length = di_length
        self.bb_length = bb_length
        self.bb_multiplier = bb_multiplier
        self.rsi_length = rsi_length
        self.adx_ceiling = adx_ceiling
        self._tr = _WilderAverage(di_length)
        self._plus_dm = _WilderAverage(di_length)
        self._minus_dm = _WilderAverage(di_length)
        self._adx = _WilderAverage(adx_smoothing)
        self._gain = _WilderAverage(rsi_length)
        self._loss = _WilderAverage(rsi_length)
        self._closes: deque[float] = deque(maxlen=bb_length)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._schedule = _SignalSchedule()

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool, bool, bool]:
        """Return long entry, short entry, long close, and short close flags."""
        psar = self.psar.update(high, low, close)
        self._closes.append(close)

        if self._previous_close is None:
            change = 0.0
            true_range = high - low
            plus_move = 0.0
            minus_move = 0.0
        else:
            change = close - self._previous_close
            up_move = high - float(self._previous_high)
            down_move = float(self._previous_low) - low
            plus_move = up_move if up_move > down_move and up_move > 0 else 0.0
            minus_move = down_move if down_move > up_move and down_move > 0 else 0.0
            true_range = max(high - low, abs(high - self._previous_close), abs(low - self._previous_close))

        tr = self._tr.update(true_range)
        plus_smoothed = self._plus_dm.update(plus_move)
        minus_smoothed = self._minus_dm.update(minus_move)
        gain = self._gain.update(max(change, 0.0))
        loss = self._loss.update(max(-change, 0.0))
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

        plus_di: float | None = None
        adx: float | None = None
        if tr is not None and plus_smoothed is not None and minus_smoothed is not None:
            plus_di = 0.0 if tr == 0 else 100.0 * plus_smoothed / tr
            minus_di = 0.0 if tr == 0 else 100.0 * minus_smoothed / tr
            total = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / (1.0 if total == 0 else total)
            adx = self._adx.update(dx)

        long_condition = False
        short_condition = False
        if (
            psar is not None
            and adx is not None
            and plus_di is not None
            and gain is not None
            and loss is not None
            and len(self._closes) == self.bb_length
        ):
            basis = sum(self._closes) / self.bb_length
            variance = sum((value - basis) ** 2 for value in self._closes) / self.bb_length
            deviation = self.bb_multiplier * sqrt(variance)
            upper = basis + deviation
            lower = basis - deviation
            if loss == 0:
                rsi = 100.0
            elif plus_di == 0:
                # The FMZ source checks the ADX positive-direction value here.
                rsi = 0.0
            else:
                rsi = 100.0 - 100.0 / (1.0 + gain / loss)
            short_condition = adx < self.adx_ceiling and high >= upper and rsi >= 70.0 and psar < close
            long_condition = adx < self.adx_ceiling and low <= lower and rsi <= 30.0 and psar > close

        return self._schedule.update(long_condition, short_condition)

    def reset(self) -> None:
        self.psar.reset()
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._gain.reset()
        self._loss.reset()
        self._closes.clear()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self._schedule.reset()


class DualMovingAverageRsiIndicatorCombinationReversalStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    adx_smoothing: PositiveInt = 30
    di_length: PositiveInt = 30
    bb_length: PositiveInt = 50
    bb_multiplier: PositiveFloat = 0.5
    alert_level: PositiveFloat = 0.1
    impulse_level: PositiveFloat = 0.75
    rsi_length: PositiveInt = 14
    adx_ceiling: PositiveFloat = 18.5
    quantity: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7


class DualMovingAverageRsiIndicatorCombinationReversalStrategy(Strategy):
    """Trade FMZ Bollinger, RSI, ADX, and PSAR reversal signals on hourly bars."""

    def __init__(self, config: DualMovingAverageRsiIndicatorCombinationReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.psar_start > config.psar_maximum or config.psar_increment > config.psar_maximum:
            raise ValueError("PSAR start and increment must not exceed the maximum")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
            int(config.adx_smoothing),
            int(config.di_length),
            int(config.bb_length),
            float(config.bb_multiplier),
            int(config.rsi_length),
            float(config.adx_ceiling),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, execute=True)

    def _advance(self, bar: Bar, execute: bool) -> None:
        flags = self._signals.update(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())
        if not execute or self._has_pending():
            return
        long_entry, short_entry, long_close, short_close = flags
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and (long_close or short_entry):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if is_short and (short_close or long_entry):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
        if long_entry and not is_long:
            self._enter(OrderSide.BUY)
        elif short_entry and not is_short:
            self._enter(OrderSide.SELL)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.quantity), round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
