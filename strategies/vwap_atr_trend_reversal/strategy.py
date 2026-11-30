from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Any

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RollingWma:
    """Calculate Pine-style WMA values over a fixed rolling window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._weight_sum = period * (period + 1) / 2.0

    def update(self, value: float) -> float | None:
        """Return the WMA after the window is full, otherwise return None."""
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(
            item * weight
            for weight, item in enumerate(self._values, start=1)
        ) / self._weight_sum

    def reset(self) -> None:
        self._values.clear()


class ModifiedAtrState:
    """Track the source's Hull-style weighted true-range calculation."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._fast = RollingWma(max(1, length // 2))
        self._slow = RollingWma(length)
        self._outer = RollingWma(max(1, round(sqrt(length))))
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the modified ATR after all nested WMA windows are ready."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        fast = self._fast.update(true_range)
        slow = self._slow.update(true_range)
        if fast is None or slow is None:
            return None
        return self._outer.update(2.0 * fast - slow)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._outer.reset()
        self._previous_close = None


class WeeklyVwapState:
    """Track close-price VWAP anchored to UTC ISO weeks for Binance bars."""

    def __init__(self) -> None:
        self._week: tuple[int, int] | None = None
        self._price_volume = 0.0
        self._volume = 0.0

    def update(self, timestamp_ns: int, close: float, volume: float) -> float | None:
        """Return the current weekly VWAP, or None when cumulative volume is zero."""
        timestamp = BarTimestamp.to_datetime(timestamp_ns)
        iso = timestamp.isocalendar()
        week = (iso.year, iso.week)
        if week != self._week:
            self._week = week
            self._price_volume = 0.0
            self._volume = 0.0
        self._price_volume += close * volume
        self._volume += volume
        if self._volume == 0.0:
            return None
        return self._price_volume / self._volume

    def reset(self) -> None:
        self._week = None
        self._price_volume = 0.0
        self._volume = 0.0


class BarTimestamp:
    """Convert Nautilus nanosecond timestamps without coupling helpers to Bar."""

    @staticmethod
    def to_datetime(timestamp_ns: int):
        """Return an aware UTC datetime for a nanosecond Unix timestamp."""
        from datetime import datetime
        from datetime import timezone

        return datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc)


def entry_levels(
    *,
    close: float,
    vwap: float,
    modified_atr: float,
    atr_percent: float,
) -> tuple[float | None, float | None]:
    """Return optional long and short stop prices as ``(long_stop, short_stop)``."""
    offset = modified_atr * atr_percent / 100.0
    return (
        close + offset if vwap < close else None,
        close - offset if vwap > close else None,
    )


class VwapAtrTrendReversalConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ weekly VWAP and modified-ATR strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 9
    atr_percent: PositiveFloat = 91.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 8


class VwapAtrTrendReversal(Strategy):
    """Maintain persistent stop entries around close when VWAP confirms direction.

    Each qualifying bar replaces that side's stop entry. A side remains pending
    when its condition later becomes false, matching Pine strategy.entry behavior.
    Opposite stops use reversal quantity when a net position already exists.
    """

    def __init__(self, config: VwapAtrTrendReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = ModifiedAtrState(config.length)
        self.vwap = WeeklyVwapState()
        self._entry_orders: dict[OrderSide, Any] = {}

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        levels = self._update(bar)
        if levels is None:
            return
        long_stop, short_stop = levels
        if long_stop is not None and not self.portfolio.is_net_long(self.config.instrument_id):
            self._replace_entry(OrderSide.BUY, long_stop)
        if short_stop is not None and not self.portfolio.is_net_short(self.config.instrument_id):
            self._replace_entry(OrderSide.SELL, short_stop)

    def _update(self, bar: Bar) -> tuple[float | None, float | None] | None:
        """Update both indicators and return stop levels once they are ready."""
        close = bar.close.as_double()
        modified_atr = self.atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        vwap = self.vwap.update(bar.ts_event, close, bar.volume.as_double())
        if modified_atr is None or vwap is None:
            return None
        return entry_levels(
            close=close,
            vwap=vwap,
            modified_atr=modified_atr,
            atr_percent=float(self.config.atr_percent),
        )

    def _replace_entry(self, side: OrderSide, trigger: float) -> None:
        """Cancel an open side order and submit its source-equivalent replacement."""
        assert self.instrument is not None
        existing = self._entry_orders.get(side)
        if existing is not None and existing.is_open:
            self.cancel_order(existing)

        reversal_size = float(self.config.trade_size)
        net_position = float(self.portfolio.net_position(self.config.instrument_id))
        if (side == OrderSide.BUY and net_position < 0.0) or (
            side == OrderSide.SELL and net_position > 0.0
        ):
            reversal_size += abs(net_position)
        try:
            quantity = self.instrument.make_qty(reversal_size, round_down=True)
            trigger_price = self.instrument.make_price(trigger)
        except ValueError:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
        )
        self._entry_orders[side] = order
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.vwap.reset()
        self._entry_orders.clear()
