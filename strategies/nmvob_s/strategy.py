from __future__ import annotations

from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class NMVOBSConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable inputs of FMZ strategy 362503."""

    instrument_id: InstrumentId
    bar_type: BarType
    starting_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 5.0
    stop_loss_pillars: int = 0
    take_profit_ratio: PositiveFloat = 1.0
    macd_fast: PositiveInt = 13
    macd_slow: PositiveInt = 21
    macd_trigger: PositiveInt = 9
    macd_normalize: PositiveInt = 50
    macd_ma_type: PositiveInt = 1
    volatility_length: PositiveInt = 100
    bollinger_length: PositiveInt = 34
    bollinger_stddev: PositiveFloat = 2.0
    warmup_days: PositiveInt = 5


class NMVOBS(Strategy):
    """Trade normalized-MACD, volatility, and Bollinger confluence signals."""

    def __init__(self, config: NMVOBSConfig) -> None:
        super().__init__(config)
        if config.stop_loss_pillars < 0:
            raise ValueError("stop_loss_pillars must be non-negative")
        if config.macd_ma_type not in (1, 2, 3):
            raise ValueError("macd_ma_type must be 1, 2, or 3")

        self.instrument: Instrument | None = None
        self._opens: list[float] = []
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self._macd_signal_type: int | None = None
        self._macd_signal_position = 0
        self._entry_price: float | None = None
        self._entry_quantity = 0.0
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._strategy_equity = float(config.starting_capital)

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
            self._append_bar(data)
            self._advance_signal_state()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._append_bar(bar)
        close = self._closes[-1]
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._exit_reached(
                is_long=is_long,
                close=close,
                stop_price=self._stop_price,
                target_price=self._target_price,
            ):
                self._record_source_equity(is_long=is_long, close=close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        order_side = self._advance_signal_state()
        if order_side is not None:
            self._enter(order_side, close)

    def _advance_signal_state(self) -> OrderSide | None:
        """Advance state for one appended bar and return its optional entry side."""
        side = self._entry_signal(
            opens=self._opens,
            highs=self._highs,
            lows=self._lows,
            closes=self._closes,
            fast=self.config.macd_fast,
            slow=self.config.macd_slow,
            trigger=self.config.macd_trigger,
            normalize=self.config.macd_normalize,
            ma_type=self.config.macd_ma_type,
            volatility_length=self.config.volatility_length,
            bollinger_length=self.config.bollinger_length,
            bollinger_stddev=self.config.bollinger_stddev,
            signal_type=self._macd_signal_type,
            signal_position=self._macd_signal_position,
        )
        self._macd_signal_type, self._macd_signal_position, order_side = side
        return order_side

    def _append_bar(self, bar: Bar) -> None:
        self._opens.append(bar.open.as_double())
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())

    @classmethod
    def _entry_signal(
        cls,
        *,
        opens: list[float],
        highs: list[float],
        lows: list[float],
        closes: list[float],
        fast: int,
        slow: int,
        trigger: int,
        normalize: int,
        ma_type: int,
        volatility_length: int,
        bollinger_length: int,
        bollinger_stddev: float,
        signal_type: int | None,
        signal_position: int,
    ) -> tuple[int | None, int, OrderSide | None]:
        """Return updated MACD state and an optional entry side for the latest bar."""
        mac_norm, trigger_line = cls._normalized_macd(
            closes,
            fast=fast,
            slow=slow,
            trigger=trigger,
            normalize=normalize,
            ma_type=ma_type,
        )
        crossed_up = cls._crossed(mac_norm, trigger_line, upward=True)
        crossed_down = cls._crossed(mac_norm, trigger_line, upward=False)
        if crossed_up:
            signal_type, signal_position = 1, 0
        elif crossed_down:
            signal_type, signal_position = 0, 0
        else:
            signal_position += 1

        if len(closes) < max(volatility_length + 1, bollinger_length):
            return signal_type, signal_position, None

        spikes = [close - open_ for close, open_ in zip(closes, opens)]
        stdev_now = cls._population_stdev(spikes[-volatility_length:])
        stdev_previous = cls._population_stdev(spikes[-volatility_length - 1 : -1])
        spike_cross_up = spikes[-1] > stdev_now and spikes[-2] <= stdev_previous
        spike_cross_down = spikes[-1] < -stdev_now and spikes[-2] >= -stdev_previous

        band_values = closes[-bollinger_length:]
        basis = sum(band_values) / bollinger_length
        deviation = bollinger_stddev * cls._population_stdev(band_values)
        upper = basis + deviation
        lower = basis - deviation
        long_band = lows[-1] < basis and closes[-1] > basis and highs[-1] < upper
        short_band = highs[-1] > basis and closes[-1] < basis and lows[-1] > lower

        if signal_type == 1 and signal_position <= 10 and spike_cross_up and long_band:
            return signal_type, signal_position, OrderSide.BUY
        if signal_type == 0 and signal_position <= 10 and spike_cross_down and short_band:
            return signal_type, signal_position, OrderSide.SELL
        return signal_type, signal_position, None

    @classmethod
    def _normalized_macd(
        cls,
        values: list[float],
        *,
        fast: int,
        slow: int,
        trigger: int,
        normalize: int,
        ma_type: int,
    ) -> tuple[list[float | None], list[float | None]]:
        """Return Pine-compatible normalized MACD and trigger series."""
        fast_line = cls._moving_average(values, fast, ma_type)
        slow_line = cls._moving_average(values, slow, ma_type)
        mac: list[float | None] = []
        for short_value, long_value in zip(fast_line, slow_line):
            if short_value is None or long_value is None:
                mac.append(None)
                continue
            ratio = min(short_value, long_value) / max(short_value, long_value)
            mac.append(1.0 - ratio if short_value > long_value else ratio - 1.0)

        normalized: list[float | None] = []
        for index, value in enumerate(mac):
            if value is None:
                normalized.append(None)
                continue
            if normalize < 2:
                normalized.append(value)
                continue
            window = mac[index - normalize + 1 : index + 1]
            if len(window) != normalize or any(item is None for item in window):
                normalized.append(None)
                continue
            numeric = [float(item) for item in window if item is not None]
            low = min(numeric)
            high = max(numeric)
            normalized.append(((value - low) / (high - low + 0.000001) * 2.0) - 1.0)

        trigger_line = cls._moving_average_optional(normalized, trigger, 2)
        return normalized, trigger_line

    @staticmethod
    def _moving_average(values: list[float], length: int, ma_type: int) -> list[float | None]:
        if ma_type == 1:
            result: list[float | None] = [None] * len(values)
            if len(values) < length:
                return result
            ema = sum(values[:length]) / length
            result[length - 1] = ema
            alpha = 2.0 / (length + 1.0)
            for index in range(length, len(values)):
                ema = alpha * values[index] + (1.0 - alpha) * ema
                result[index] = ema
            return result
        return NMVOBS._moving_average_optional([float(value) for value in values], length, ma_type)

    @staticmethod
    def _moving_average_optional(
        values: list[float | None],
        length: int,
        ma_type: int,
    ) -> list[float | None]:
        result: list[float | None] = []
        weights = list(range(1, length + 1))
        weight_sum = sum(weights)
        for index in range(len(values)):
            window = values[index - length + 1 : index + 1]
            if len(window) != length or any(value is None for value in window):
                result.append(None)
                continue
            numeric = [float(value) for value in window if value is not None]
            if ma_type == 2:
                result.append(sum(value * weight for value, weight in zip(numeric, weights)) / weight_sum)
            else:
                result.append(sum(numeric) / length)
        return result

    @staticmethod
    def _crossed(
        first: list[float | None],
        second: list[float | None],
        *,
        upward: bool,
    ) -> bool:
        if len(first) < 2 or any(value is None for value in first[-2:] + second[-2:]):
            return False
        first_previous, first_now = float(first[-2]), float(first[-1])
        second_previous, second_now = float(second[-2]), float(second[-1])
        if upward:
            return first_now > second_now and first_previous <= second_previous
        return first_now < second_now and first_previous >= second_previous

    @staticmethod
    def _population_stdev(values: list[float]) -> float:
        mean = sum(values) / len(values)
        return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))

    @staticmethod
    def _exit_reached(
        *,
        is_long: bool,
        close: float,
        stop_price: float | None,
        target_price: float | None,
    ) -> bool:
        """Return whether the bar close reaches the frozen source risk levels."""
        if stop_price is None or target_price is None:
            return False
        if is_long:
            return close <= stop_price or close >= target_price
        return close >= stop_price or close <= target_price

    def _enter(self, side: OrderSide, close: float) -> None:
        """Freeze source risk levels and submit one entry from the signal bar."""
        assert self.instrument is not None
        pillar_count = self.config.stop_loss_pillars + 1
        if len(self._lows) < pillar_count:
            return
        stop_price = (
            min(self._lows[-pillar_count:])
            if side == OrderSide.BUY
            else max(self._highs[-pillar_count:])
        )
        target_distance = abs(close - stop_price) * self.config.take_profit_ratio
        target_price = close + target_distance if side == OrderSide.BUY else close - target_distance
        raw_quantity = (self._strategy_equity * self.config.leverage) / close
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning(f"Calculated quantity is invalid for the instrument: {raw_quantity}")
            return

        self._entry_price = close
        self._entry_quantity = quantity.as_double()
        self._stop_price = stop_price
        self._target_price = target_price
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _record_source_equity(self, *, is_long: bool, close: float) -> None:
        if self._entry_price is None:
            return
        move = close - self._entry_price if is_long else self._entry_price - close
        self._strategy_equity += move * self._entry_quantity
        self._entry_price = None
        self._entry_quantity = 0.0
        self._stop_price = None
        self._target_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._macd_signal_type = None
        self._macd_signal_position = 0
        self._entry_price = None
        self._entry_quantity = 0.0
        self._stop_price = None
        self._target_price = None
        self._strategy_equity = float(self.config.starting_capital)
