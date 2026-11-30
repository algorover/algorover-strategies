from __future__ import annotations

from collections import deque
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def weighted_moving_average(values: list[float]) -> float:
    """Return a linearly weighted average with the newest value weighted most."""
    if not values:
        raise ValueError("values must not be empty")
    denominator = len(values) * (len(values) + 1) / 2
    return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator


def breakout_signals(
    *,
    low: float,
    high: float,
    average: float,
    price_drop: float,
    price_climb: float,
) -> tuple[bool, bool]:
    """Return the source long and short reversal conditions in source order."""
    enter_long = low + price_drop < average
    enter_short = high - price_climb > average
    return enter_long, enter_short


def session_contains(
    timestamp: datetime,
    *,
    start: time,
    end: time,
    timezone_name: str,
) -> bool:
    """Evaluate an inclusive-start, exclusive-end session, including overnight sessions."""
    local_time = timestamp.astimezone(ZoneInfo(timezone_name)).time().replace(tzinfo=None)
    if start < end:
        return start <= local_time < end
    return local_time >= start or local_time < end


class WmaBreakoutReversalConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wma_length: PositiveInt = 20
    price_drop: PositiveFloat = 0.003
    price_climb: PositiveFloat = 0.003
    trailing_stop: bool = True
    stop_ticks: PositiveInt = 10
    profit_ticks: PositiveInt = 5
    limit_time_of_day: bool = True
    session_start: str = "16:00"
    session_end: str = "05:00"
    session_timezone: str = "UTC"
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class WmaBreakoutReversal(Strategy):
    """WMA distance reversal entries with source tick-based profit and stop exits.

    FMZ strategy 433548 enters long when the bar low is below the WMA by more
    than ``price_drop`` and enters short when the high is above it by more than
    ``price_climb``. When both conditions are true, the later source short entry
    takes precedence. The default overnight entry session uses the Binance
    exchange timezone because the source does not pass a timezone to Pine.
    """

    def __init__(self, config: WmaBreakoutReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.wma_length))
        self._session_start = time.fromisoformat(config.session_start)
        self._session_end = time.fromisoformat(config.session_end)
        ZoneInfo(config.session_timezone)
        self._entry_side = "flat"
        self._entry_price = 0.0
        self._trail_extreme = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and self._exit_hit(high=high, low=low, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_exit_state()
            is_long = is_short = False

        enter_long, enter_short = signals
        if enter_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(OrderSide.SELL, close)
        elif enter_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        if len(self._closes) < int(self.config.wma_length):
            return None
        average = weighted_moving_average(list(self._closes))
        if not trade:
            return None
        if self.config.limit_time_of_day:
            timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
            if not session_contains(
                timestamp,
                start=self._session_start,
                end=self._session_end,
                timezone_name=self.config.session_timezone,
            ):
                return False, False
        return breakout_signals(
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            average=average,
            price_drop=float(self.config.price_drop),
            price_climb=float(self.config.price_climb),
        )

    def _open(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            return
        self._entry_side = "long" if side == OrderSide.BUY else "short"
        self._entry_price = price
        self._trail_extreme = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _exit_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._entry_side == "flat" or self.instrument is None:
            return False
        tick_size = self.instrument.price_increment.as_double()
        profit_distance = float(self.config.profit_ticks) * tick_size
        stop_distance = float(self.config.stop_ticks) * tick_size
        if is_long:
            profit_hit = high >= self._entry_price + profit_distance
            if self.config.trailing_stop:
                self._trail_extreme = max(self._trail_extreme, high)
                stop_hit = low <= self._trail_extreme - stop_distance
            else:
                stop_hit = low <= self._entry_price - stop_distance
        else:
            profit_hit = low <= self._entry_price - profit_distance
            if self.config.trailing_stop:
                self._trail_extreme = min(self._trail_extreme, low)
                stop_hit = high >= self._trail_extreme + stop_distance
            else:
                stop_hit = high >= self._entry_price + stop_distance
        return profit_hit or stop_hit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reset_exit_state(self) -> None:
        self._entry_side = "flat"
        self._entry_price = 0.0
        self._trail_extreme = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._reset_exit_state()
