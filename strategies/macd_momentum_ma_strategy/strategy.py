from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def true_range(high: float, low: float, previous_close: float | None) -> float:
    """Return PineScript true range for one completed bar."""
    if previous_close is None:
        return high - low
    return max(high - low, abs(high - previous_close), abs(low - previous_close))


def entry_direction(
    *,
    previous_close: float,
    close: float,
    previous_sma: float,
    sma: float,
    macd: float,
    signal: float,
) -> str | None:
    """Return the FMZ entry direction, or None when no entry is requested."""
    if close > sma and previous_close <= previous_sma and macd > signal:
        return "LONG"
    if close < sma and previous_close >= previous_sma and macd < signal:
        return "SHORT"
    return None


class _SimpleMovingAverage:
    """Maintain an exact fixed-window simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return sum(self.values) / len(self.values)

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _Macd:
    """Reproduce ta.macd with EMA fast, slow, and signal lines."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdMomentumMaStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for the daily MACD momentum and SMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 20
    atr_multiplier: PositiveFloat = 0.75
    sma_period: PositiveInt = 32
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40


class MacdMomentumMaStrategy(Strategy):
    """Bar-based migration of FMZ strategy 442565."""

    def __init__(self, config: MacdMomentumMaStrategyConfig) -> None:
        super().__init__(config)
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("MACD fast period must be less than slow period")

        self.instrument: Instrument | None = None
        self.atr = _SimpleMovingAverage(config.atr_length)
        self.sma = _SimpleMovingAverage(config.sma_period)
        self.macd = _Macd(
            config.macd_fast_period,
            config.macd_slow_period,
            config.macd_signal_period,
        )
        self.previous_close: float | None = None
        self.previous_sma: float | None = None
        self.long_order_id: ClientOrderId | None = None
        self.short_order_id: ClientOrderId | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        bar_true_range = true_range(
            bar.high.as_double(),
            bar.low.as_double(),
            self.previous_close,
        )
        self.atr.update_raw(bar_true_range)
        self.sma.update_raw(close)
        self.macd.update_raw(close)

        previous_close = self.previous_close
        previous_sma = self.previous_sma
        self.previous_close = close
        if self.sma.initialized:
            self.previous_sma = self.sma.value
        if not self.atr.initialized or not self.sma.initialized or not self.macd.initialized:
            return

        sma = self.sma.value
        if not trade or previous_close is None or previous_sma is None:
            return

        direction = entry_direction(
            previous_close=previous_close,
            close=close,
            previous_sma=previous_sma,
            sma=sma,
            macd=self.macd.line,
            signal=self.macd.signal.value,
        )
        stop_distance = self.atr.value * self.config.atr_multiplier
        if direction == "LONG":
            self._submit_stop_entry(OrderSide.BUY, close + stop_distance)
        elif direction == "SHORT":
            self._submit_stop_entry(OrderSide.SELL, close - stop_distance)

    def _submit_stop_entry(self, side: OrderSide, trigger: float) -> None:
        """Replace the same-direction Pine entry ID with a stop-market order."""
        assert self.instrument is not None
        tracked_id = self.long_order_id if side == OrderSide.BUY else self.short_order_id
        if tracked_id is not None:
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ):
                if order.client_order_id == tracked_id:
                    self.cancel_order(order)
                    break

        quantity_value = self.config.trade_size
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            if side == OrderSide.BUY and position.is_short:
                quantity_value += position.quantity.as_double()
            elif side == OrderSide.SELL and position.is_long:
                quantity_value += position.quantity.as_double()

        quantity = self.instrument.make_qty(quantity_value)
        trigger_price = self.instrument.make_price(trigger)
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
        )
        self.submit_order(order)
        if side == OrderSide.BUY:
            self.long_order_id = order.client_order_id
        else:
            self.short_order_id = order.client_order_id

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.sma.reset()
        self.macd.reset()
        self.previous_close = None
        self.previous_sma = None
        self.long_order_id = None
        self.short_order_id = None
