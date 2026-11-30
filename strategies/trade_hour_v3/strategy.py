from __future__ import annotations

import math
from datetime import datetime
from datetime import timedelta
from zoneinfo import ZoneInfo
from zoneinfo import ZoneInfoNotFoundError

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SUPPORTED_SOURCES = frozenset({"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"})


class TradeHourV3Signal:
    """Reproduce the cumulative ROC-weighted hour signals from the source."""

    def __init__(
        self,
        timezone_name: str = "Europe/London",
        source: str = "close",
        roc_period: int = 1,
    ) -> None:
        if source not in SUPPORTED_SOURCES:
            raise ValueError(f"Unsupported source: {source}")
        if roc_period <= 0:
            raise ValueError("roc_period must be positive")
        try:
            self.timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown timezone: {timezone_name}") from exc
        self.source = source
        self.roc_period = roc_period
        self._values: list[float] = []
        self._buy_weighted_sum = 0.0
        self._buy_weight_sum = 0.0
        self._sell_weighted_sum = 0.0
        self._sell_weight_sum = 0.0

    def update(
        self,
        bar_time: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool]:
        """Append one completed bar and return the long and short order signals."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        value = self._source_value(open_price, high, low, close)
        self._values.append(value)
        if len(self._values) <= self.roc_period:
            return False, False

        previous = self._values[-self.roc_period - 1]
        if previous == 0.0:
            return False, False
        roc = 100.0 * (value - previous) / previous
        hour = bar_time.astimezone(self.timezone).hour
        self._buy_weighted_sum += roc * hour
        self._buy_weight_sum += roc

        buy_hour = self._safe_ratio(self._buy_weighted_sum, self._buy_weight_sum)
        sell_hour: float | None = None
        # Pine yields an undefined reciprocal expression when ROC is zero.
        if roc != 0.0:
            reciprocal = 1.0 / roc
            self._sell_weighted_sum += reciprocal * hour
            self._sell_weight_sum += reciprocal
            sell_hour = self._safe_ratio(self._sell_weighted_sum, self._sell_weight_sum)

        return (
            buy_hour is not None and hour == self._pine_round(buy_hour),
            sell_hour is not None and hour == self._pine_round(sell_hour),
        )

    def _source_value(self, open_price: float, high: float, low: float, close: float) -> float:
        """Return the selected Pine price source for one bar."""
        if self.source == "open":
            return open_price
        if self.source == "high":
            return high
        if self.source == "low":
            return low
        if self.source == "hl2":
            return (high + low) / 2.0
        if self.source == "hlc3":
            return (high + low + close) / 3.0
        if self.source == "hlcc4":
            return (high + low + close + close) / 4.0
        if self.source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float) -> float | None:
        if denominator == 0.0:
            return None
        result = numerator / denominator
        return result if math.isfinite(result) else None

    @staticmethod
    def _pine_round(value: float) -> int:
        return math.floor(value + 0.5) if value >= 0.0 else math.ceil(value - 0.5)

    def reset(self) -> None:
        """Clear all price history and cumulative weighted sums."""
        self._values.clear()
        self._buy_weighted_sum = 0.0
        self._buy_weight_sum = 0.0
        self._sell_weighted_sum = 0.0
        self._sell_weight_sum = 0.0


class TradeHourV3StrategyConfig(StrategyConfig, frozen=True):
    """FMZ 380530 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    timezone_name: str = "Europe/London"
    source: str = "close"
    roc_period: PositiveInt = 1
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4
    trade_start_ns: PositiveInt = 1


class TradeHourV3Strategy(Strategy):
    """Submit source-equivalent long and short market orders on matching hours."""

    def __init__(self, config: TradeHourV3StrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = TradeHourV3Signal(
            timezone_name=config.timezone_name,
            source=config.source,
            roc_period=int(config.roc_period),
        )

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
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, self.signal.timezone)
        long_signal, short_signal = self.signal.update(
            bar_time,
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        if long_signal:
            self._submit_market_order(OrderSide.BUY)
        if short_signal:
            self._submit_market_order(OrderSide.SELL)

    def _submit_market_order(self, side: OrderSide) -> None:
        """Submit one independent order, preserving strategy.order accumulation."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.quantity), round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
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
        self.signal.reset()
