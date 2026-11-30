from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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


PositionState = Literal["FLAT", "LONG", "SHORT"]


def weighted_average(values: list[float]) -> float:
    """Return a linearly weighted average with the newest value weighted most."""
    denominator = len(values) * (len(values) + 1) / 2
    return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator


def trend_step(
    close: float,
    previous_highest: float | None,
    previous_lowest: float | None,
    previous_average_true_range: float | None,
    previous_trailing_line: float,
    previous_trend: int,
    multiplier: float,
) -> tuple[float, int]:
    """Return the recursive trailing line and trend state for one source bar."""
    trailing_line = previous_trailing_line
    if (
        previous_highest is not None
        and previous_lowest is not None
        and previous_average_true_range is not None
    ):
        high_limit = previous_highest - previous_average_true_range * multiplier
        low_limit = previous_lowest + previous_average_true_range * multiplier
        if close > high_limit and close > low_limit:
            trailing_line = high_limit
        elif close < low_limit and close < high_limit:
            trailing_line = low_limit

    if close > trailing_line:
        trend = 1
    elif close < trailing_line:
        trend = -1
    else:
        trend = previous_trend
    return trailing_line, trend


def fmz_signal(
    trend: int,
    macd_histogram: float,
    macd_control: bool,
    position: PositionState,
) -> str | None:
    """Return the position action implied by the PineScript entry conditions."""
    wants_long = trend == 1 and (not macd_control or macd_histogram > 0.0)
    wants_short = trend == -1
    if wants_long and position == "FLAT":
        return "ENTER_LONG"
    if wants_long and position == "SHORT":
        return "REVERSE_LONG"
    if wants_short and position == "FLAT":
        return "ENTER_SHORT"
    if wants_short and position == "LONG":
        return "REVERSE_SHORT"
    return None


class MacdTrendTraderConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ MACD trend trader strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 21
    multiplier: PositiveFloat = 3.0
    macd_control: bool = True
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40


class MacdTrendTrader(Strategy):
    """Daily bar migration of FMZ strategy 440808."""

    def __init__(self, config: MacdTrendTraderConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(12)
        self.slow_ema = ExponentialMovingAverage(26)
        self.signal_ema = ExponentialMovingAverage(9)
        self.highs: deque[float] = deque(maxlen=config.length)
        self.lows: deque[float] = deque(maxlen=config.length)
        self.true_ranges: deque[float] = deque(maxlen=config.length)
        self.previous_close: float | None = None
        self.previous_highest: float | None = None
        self.previous_lowest: float | None = None
        self.previous_average_true_range: float | None = None
        self.trailing_line = 0.0
        self.trend = 0
        self.macd = 0.0
        self.macd_histogram = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )

        self.trailing_line, self.trend = trend_step(
            close,
            self.previous_highest,
            self.previous_lowest,
            self.previous_average_true_range,
            self.trailing_line,
            self.trend,
            self.config.multiplier,
        )

        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        if self.fast_ema.initialized and self.slow_ema.initialized:
            self.macd = self.fast_ema.value - self.slow_ema.value
            self.signal_ema.update_raw(self.macd)
            if self.signal_ema.initialized:
                self.macd_histogram = self.macd - self.signal_ema.value

        self.highs.append(high)
        self.lows.append(low)
        self.true_ranges.append(true_range)
        if len(self.true_ranges) == self.config.length:
            self.previous_highest = max(self.highs)
            self.previous_lowest = min(self.lows)
            self.previous_average_true_range = weighted_average(list(self.true_ranges))
        self.previous_close = close

        if (
            not trade
            or not self.signal_ema.initialized
            or self._has_pending_orders()
        ):
            return
        action = fmz_signal(
            self.trend,
            self.macd_histogram,
            self.config.macd_control,
            self._position(),
        )
        if action == "ENTER_LONG":
            self._submit_entry(OrderSide.BUY)
        elif action == "ENTER_SHORT":
            self._submit_entry(OrderSide.SELL)
        elif action == "REVERSE_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_entry(OrderSide.BUY)
        elif action == "REVERSE_SHORT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_entry(OrderSide.SELL)

    def _position(self) -> PositionState:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.highs.clear()
        self.lows.clear()
        self.true_ranges.clear()
        self.previous_close = None
        self.previous_highest = None
        self.previous_lowest = None
        self.previous_average_true_range = None
        self.trailing_line = 0.0
        self.trend = 0
        self.macd = 0.0
        self.macd_histogram = 0.0
