from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def signal_action(
    *,
    close: float,
    previous_close: float,
    ema: float,
    previous_ema: float,
    histogram: float,
    previous_histogram: float,
    position: str,
) -> str | None:
    """Return the action produced by the FMZ bar conditions."""
    long_signal = (
        close > ema
        and close > previous_close
        and ema > previous_ema
        and histogram > 0.0
        and previous_histogram < 0.0
    )
    short_signal = (
        close < ema
        and close < previous_close
        and ema < previous_ema
        and histogram < 0.0
        and previous_histogram > 0.0
    )
    if position == "FLAT" and long_signal:
        return "ENTER_LONG"
    if position == "LONG" and short_signal:
        return "EXIT_LONG"
    return None


class _Macd:
    """Calculate the FMZ EMA-based MACD histogram from raw values."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def histogram(self) -> float:
        return self.line - self.signal.value

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdOscillatorEmaCrossoverConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ MACD oscillator and EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 9
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    use_heikin_ashi: bool = False
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 7


class MacdOscillatorEmaCrossover(Strategy):
    """Bar-based migration of FMZ strategy 427672."""

    def __init__(self, config: MacdOscillatorEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        self.instrument: Instrument | None = None
        self.trend_ema = ExponentialMovingAverage(config.ema_length)
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_length)
        self.previous_close: float | None = None
        self.previous_ema: float | None = None
        self.previous_histogram: float | None = None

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
        source = (bar.high.as_double() + bar.low.as_double()) / 2.0
        close = self._signal_close(bar)
        self.trend_ema.update_raw(source)
        self.macd.update_raw(source)
        if not self.trend_ema.initialized or not self.macd.initialized:
            return

        ema = self.trend_ema.value
        histogram = self.macd.histogram
        previous_close = self.previous_close
        previous_ema = self.previous_ema
        previous_histogram = self.previous_histogram
        self.previous_close = close
        self.previous_ema = ema
        self.previous_histogram = histogram
        if (
            not trade
            or previous_close is None
            or previous_ema is None
            or previous_histogram is None
            or self._has_pending_orders()
        ):
            return

        action = signal_action(
            close=close,
            previous_close=previous_close,
            ema=ema,
            previous_ema=previous_ema,
            histogram=histogram,
            previous_histogram=previous_histogram,
            position=self._position(),
        )
        if action == "ENTER_LONG":
            self._enter_long()
        elif action == "EXIT_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _signal_close(self, bar: Bar) -> float:
        if not self.config.use_heikin_ashi:
            return bar.close.as_double()
        return (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.trend_ema.reset()
        self.macd.reset()
        self.previous_close = None
        self.previous_ema = None
        self.previous_histogram = None
