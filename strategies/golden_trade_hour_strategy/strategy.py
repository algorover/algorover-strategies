from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timedelta, timezone as dt_timezone
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class GoldenTradeHourStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_period: PositiveInt = 1
    source: str = "close"
    timezone: str = "Europe/London"
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class TradeHourSignal:
    """Maintain Pine-compatible cumulative ROC weights for both directions."""

    def __init__(self, roc_period: int) -> None:
        if roc_period < 1:
            raise ValueError("roc_period must be at least 1")
        self.roc_period = roc_period
        self._sources: deque[float] = deque(maxlen=roc_period + 1)
        self._buy_hour_weight = 0.0
        self._buy_weight = 0.0
        self._sell_hour_weight = 0.0
        self._sell_weight = 0.0

    def update(self, source: float, hour: int) -> tuple[bool, bool]:
        """Return ``(buy_signal, sell_signal)`` after consuming one source value."""
        self._sources.append(source)
        if len(self._sources) <= self.roc_period:
            return False, False

        previous = self._sources[0]
        if previous == 0.0:
            return False, False
        indicator = 100.0 * (source - previous) / previous

        self._buy_hour_weight += indicator * hour
        self._buy_weight += indicator
        buy_hour = self._weighted_hour(self._buy_hour_weight, self._buy_weight)

        sell_hour: float | None = None
        if indicator != 0.0:
            inverse = 1.0 / indicator
            self._sell_hour_weight += inverse * hour
            self._sell_weight += inverse
            sell_hour = self._weighted_hour(self._sell_hour_weight, self._sell_weight)

        return self._matches(hour, buy_hour), self._matches(hour, sell_hour)

    @staticmethod
    def _weighted_hour(weighted_sum: float, weight_sum: float) -> float | None:
        if weight_sum == 0.0:
            return None
        value = weighted_sum / weight_sum
        return value if math.isfinite(value) else None

    @staticmethod
    def _matches(hour: int, weighted_hour: float | None) -> bool:
        if weighted_hour is None:
            return False
        rounded = (
            math.floor(weighted_hour + 0.5)
            if weighted_hour >= 0.0
            else math.ceil(weighted_hour - 0.5)
        )
        return hour == rounded


class GoldenTradeHourStrategy(Strategy):
    """Trade the cumulative ROC-weighted best long and short hours.

    FMZ strategy 427263 computes one-hour-of-day estimate from cumulative ROC
    weights and another from inverse-ROC weights. Every matching bar submits a
    fixed-size market order. Opposite orders therefore reduce or reverse the
    existing net position according to the original ``strategy.order`` flow.
    """

    _SOURCE_NAMES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: GoldenTradeHourStrategyConfig) -> None:
        super().__init__(config)
        if config.source not in self._SOURCE_NAMES:
            raise ValueError(f"Unsupported source: {config.source}")
        try:
            self._timezone = ZoneInfo(config.timezone)
        except Exception as exc:
            raise ValueError(f"Unsupported timezone: {config.timezone}") from exc
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = TradeHourSignal(int(config.roc_period))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type:
            self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        source = self._source_value(bar)
        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=dt_timezone.utc).astimezone(
            self._timezone,
        ).hour
        buy_signal, sell_signal = self._signal.update(source, hour)
        if trade and self.instrument is not None:
            if buy_signal:
                self._submit(OrderSide.BUY)
            if sell_signal:
                self._submit(OrderSide.SELL)
        return buy_signal, sell_signal

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        values = {
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close + close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return values[self.config.source]

    def _submit(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            self.log.warning(f"Invalid order quantity: {self.config.order_quantity}")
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal = TradeHourSignal(int(self.config.roc_period))
