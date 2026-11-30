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


SOURCE_START_NS = 1_648_771_200_000_000_000


class ExponentialMovingAverage:
    """Calculate Pine-style EMA values from completed source bars."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Consume one value and return the current EMA."""
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class WilderRma:
    """Calculate Pine's RMA after an arithmetic-mean seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return None until the seed is complete."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


@dataclass(frozen=True)
class SignalState:
    """Return entry and volatility-stop events for one completed bar."""

    enter_short: bool
    volatility_exit: bool


class InverseMacdDmiSignalEngine:
    """Reproduce the source MACD, DMI, and volatility-stop transitions."""

    def __init__(self, vstop_length: int, vstop_multiplier: float) -> None:
        self.fast_ema = ExponentialMovingAverage(12)
        self.slow_ema = ExponentialMovingAverage(26)
        self.signal_ema = ExponentialMovingAverage(9)
        self.true_range = WilderRma(14)
        self.plus_movement = WilderRma(14)
        self.minus_movement = WilderRma(14)
        self.atr = WilderRma(vstop_length)
        self.vstop_multiplier = vstop_multiplier
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.maximum_source: float | None = None
        self.minimum_source: float | None = None
        self.stop = 0.0
        self.uptrend = True
        self.previous_stop: float | None = None

    def update(self, high: float, low: float, close: float) -> SignalState:
        """Consume one completed bar and return source-equivalent event flags."""
        true_range, plus_dm, minus_dm = self._directional_inputs(high, low, close)
        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)

        macd = self.fast_ema.update(close) - self.slow_ema.update(close)
        signal = self.signal_ema.update(macd)
        macd_crossed_bearish = (
            self.previous_macd is not None
            and self.previous_signal is not None
            and self.previous_signal <= self.previous_macd
            and signal > macd
        )
        self.previous_macd = macd
        self.previous_signal = signal

        negative_dmi_dominates = False
        if smoothed_range is not None and smoothed_plus is not None and smoothed_minus is not None:
            if smoothed_range == 0.0:
                plus_di = 0.0
                minus_di = 0.0
            else:
                plus_di = 100.0 * smoothed_plus / smoothed_range
                minus_di = 100.0 * smoothed_minus / smoothed_range
            negative_dmi_dominates = plus_di < minus_di

        current_stop = self._update_volatility_stop(close, true_range)
        volatility_exit = (
            self.previous_close is not None
            and self.previous_stop is not None
            and self.previous_close >= self.previous_stop
            and close < current_stop
        )
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        self.previous_stop = current_stop
        return SignalState(
            enter_short=macd_crossed_bearish and negative_dmi_dominates,
            volatility_exit=volatility_exit,
        )

    def _directional_inputs(self, high: float, low: float, close: float) -> tuple[float, float, float]:
        """Return true range, positive movement, and negative movement."""
        if self.previous_close is None:
            return high - low, 0.0, 0.0
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        up = high - self.previous_high  # type: ignore[operator]
        down = self.previous_low - low  # type: ignore[operator]
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        return true_range, plus_dm, minus_dm

    def _update_volatility_stop(self, source: float, true_range: float) -> float:
        """Update the persistent stop and reset extrema whenever its trend flips."""
        atr_value = self.atr.update(true_range)
        atr_multiple = atr_value * self.vstop_multiplier if atr_value is not None else true_range
        self.maximum_source = source if self.maximum_source is None else max(self.maximum_source, source)
        self.minimum_source = source if self.minimum_source is None else min(self.minimum_source, source)
        self.stop = (
            max(self.stop, self.maximum_source - atr_multiple)
            if self.uptrend
            else min(self.stop, self.minimum_source + atr_multiple)
        )
        new_uptrend = source - self.stop >= 0.0
        if new_uptrend != self.uptrend:
            self.maximum_source = source
            self.minimum_source = source
            self.stop = source - atr_multiple if new_uptrend else source + atr_multiple
        self.uptrend = new_uptrend
        return self.stop


class InverseMacdDmiScalpingConfig(StrategyConfig, frozen=True):
    """Configuration for the bar-based FMZ 431968 migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 3.0
    vstop_length: PositiveInt = 20
    vstop_multiplier: PositiveFloat = 2.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class InverseMacdDmiScalping(Strategy):
    """Enter only short positions and preserve the source exit expressions."""

    def __init__(self, config: InverseMacdDmiScalpingConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        self.instrument: Instrument | None = None
        self.signals = InverseMacdDmiSignalEngine(config.vstop_length, config.vstop_multiplier)
        self.entry_price: float | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        state = self._update_signal(bar)
        if bar.ts_event < SOURCE_START_NS or self._has_pending_orders():
            return
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_short:
            fixed_exit = (
                self.entry_price is not None
                and bar.close.as_double() > self.entry_price * (1.0 + self.config.take_profit_pct / 100.0)
            )
            if fixed_exit or state.volatility_exit:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if state.enter_short:
            self._submit_short_entry()

    def _update_signal(self, bar: Bar) -> SignalState:
        """Update all source indicators from one completed bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_short_entry(self) -> None:
        """Submit the configured fixed-size market sell order."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.trade_size, round_down=True)
        except ValueError:
            self.log.warning(f"Quantity below instrument minimum: {self.config.trade_size}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Capture the actual short fill price used by the fixed source exit."""
        if event.instrument_id == self.config.instrument_id and event.order_side == OrderSide.SELL:
            self.entry_price = event.last_px.as_double()

    def on_position_closed(self, event) -> None:
        """Clear entry state after the strategy's short position is closed."""
        if event.instrument_id == self.config.instrument_id:
            self.entry_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = InverseMacdDmiSignalEngine(self.config.vstop_length, self.config.vstop_multiplier)
        self.entry_price = None
