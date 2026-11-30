"""Daily Ichimoku Oscillator and Stochastic Momentum Index strategy."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineEma:
    """Replicate Pine EMA recursion with the first available value as seed."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the updated EMA."""
        if self.value is None:
            self.value = value
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value


class _Sma:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Consume one value and return the average when the window is full."""
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)


def direction_signal(*, io: float, smi: float, smi_signal: float) -> str | None:
    """Return the source direction from the current indicator states."""
    if smi > smi_signal and io > 0.0:
        return "LONG"
    if smi < smi_signal and io < 0.0:
        return "SHORT"
    return None


class _IndicatorState:
    """Calculate the source IO and nested-EMA SMI from completed OHLC bars."""

    def __init__(self, percent_k_length: int, percent_d_length: int) -> None:
        self._ema_hl2_9 = _PineEma(9)
        self._ema_hl2_26 = _PineEma(26)
        self._ema_hl2_52 = _PineEma(52)
        self._sma_close_14 = _Sma(14)
        self._sma_open_14 = _Sma(14)
        self._highs: deque[float] = deque(maxlen=percent_k_length)
        self._lows: deque[float] = deque(maxlen=percent_k_length)
        self._relative_ema_1 = _PineEma(percent_d_length)
        self._relative_ema_2 = _PineEma(percent_d_length)
        self._range_ema_1 = _PineEma(percent_d_length)
        self._range_ema_2 = _PineEma(percent_d_length)
        self._smi_signal_ema = _PineEma(percent_d_length)

    def update(
        self, *, open_price: float, high: float, low: float, close: float
    ) -> str | None:
        """Update all series and return a direction when every value is ready."""
        hl2 = (high + low) / 2.0
        ema_9 = self._ema_hl2_9.update(hl2)
        ema_26 = self._ema_hl2_26.update(hl2)
        ema_52 = self._ema_hl2_52.update(hl2)
        sma_close = self._sma_close_14.update(close)
        sma_open = self._sma_open_14.update(open_price)

        self._highs.append(high)
        self._lows.append(low)
        smi: float | None = None
        smi_signal: float | None = None
        if len(self._highs) == self._highs.maxlen:
            highest = max(self._highs)
            lowest = min(self._lows)
            price_range = highest - lowest
            relative = close - (highest + lowest) / 2.0
            relative_1 = self._relative_ema_1.update(relative)
            range_1 = self._range_ema_1.update(price_range)
            relative_2 = (
                self._relative_ema_2.update(relative_1)
                if relative_1 is not None
                else None
            )
            range_2 = (
                self._range_ema_2.update(range_1) if range_1 is not None else None
            )
            if relative_2 is not None and range_2 is not None:
                smi = 0.0 if range_2 == 0.0 else relative_2 / (range_2 / 2.0) * 100.0
                smi_signal = self._smi_signal_ema.update(smi)

        io_values = (ema_9, ema_26, ema_52, sma_close, sma_open)
        if any(value is None for value in io_values) or smi is None or smi_signal is None:
            return None
        assert ema_9 is not None and ema_26 is not None and ema_52 is not None
        assert sma_close is not None and sma_open is not None
        io = ema_9 / 2.0 + ema_26 / 2.0 + sma_close - ema_52 - sma_open
        return direction_signal(io=io, smi=smi, smi_signal=smi_signal)


class IchimokuOscillatorSmiConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    percent_k_length: PositiveInt = 21
    percent_d_length: PositiveInt = 9
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60


class IchimokuOscillatorSmi(Strategy):
    """Reverse between one-unit long and short positions on daily signals.

    The source defines neither stop-loss nor take-profit behavior. Repeated
    same-direction entries are ignored, matching Pine's default pyramiding.
    """

    def __init__(self, config: IchimokuOscillatorSmiConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._indicators = _IndicatorState(
            config.percent_k_length, config.percent_d_length
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._update_indicators(bar)
        if signal is None:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return
        if signal == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
        elif signal == "SHORT" and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)

    def _update_indicators(self, bar: Bar) -> str | None:
        """Convert one completed bar into the source direction or no signal."""
        return self._indicators.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _enter(self, side: OrderSide) -> None:
        """Submit the Pine default fixed quantity as a market order."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._indicators = _IndicatorState(
            self.config.percent_k_length, self.config.percent_d_length
        )
