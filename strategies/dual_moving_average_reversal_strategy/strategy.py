from __future__ import annotations

from collections import deque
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


def next_ema(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-compatible exponentially smoothed value."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def band_scalper_signals(
    *,
    trend: int | None,
    bar_direction: int,
    previous_bar_direction: int,
    body: float,
    smoothed_body: float,
    close: float,
    high_band: float,
    low_band_2: float,
    average_entry_price: float | None,
    take_percent: float,
    bands_entry: bool,
    double_body: bool,
    allow_long: bool,
    allow_short: bool,
    counter_trend_entry: bool,
) -> tuple[bool, bool]:
    """Return eligible long and short entries from the four source signals."""
    body_threshold = smoothed_body * (2.0 if double_body else 1.0)
    large_body = body > body_threshold
    two_bearish = bar_direction == -1 and previous_bar_direction == -1
    two_bullish = bar_direction == 1 and previous_bar_direction == 1

    long_with_trend = trend == 1 and (two_bearish or (large_body and bar_direction == -1))
    short_with_trend = trend == -1 and (two_bullish or (large_body and bar_direction == 1))

    take_long = (
        average_entry_price is not None
        and close < average_entry_price * (100.0 - take_percent) / 100.0
    )
    take_short = (
        average_entry_price is not None
        and close > average_entry_price * (100.0 + take_percent) / 100.0
    )
    long_counter = (
        trend == -1
        and (two_bearish or (bands_entry and close < low_band_2))
        and take_long
    )
    short_counter = (
        trend == 1
        and (two_bullish or (bands_entry and close > high_band))
        and take_short
    )

    long_signal = allow_long and (long_with_trend or (counter_trend_entry and long_counter))
    short_signal = allow_short and (short_with_trend or (counter_trend_entry and short_counter))
    return long_signal, short_signal


class DualMovingAverageReversalConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ Noro Bands Scalper source strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    take_percent: float = 0.0
    bands_entry: bool = True
    counter_trend_entry: bool = False
    double_body: bool = True
    period: PositiveInt = 20
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class DualMovingAverageReversal(Strategy):
    """Trade the source price-channel pullback and reversal signals.

    Despite the published FMZ title, the supplied code is Noro's Bands
    Scalper v1.4 rather than a dual moving-average crossover. The strategy
    keeps the source's persistent channel trend, candle-body conditions,
    optional band entries, and optional counter-trend reversals.
    """

    _BODY_EMA_PERIOD = 30

    def __init__(self, config: DualMovingAverageReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=config.period)
        self._distances: deque[float] = deque(maxlen=config.period)
        self._body_ema: float | None = None
        self._trend: int | None = None
        self._previous_bar_direction = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update(bar)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update channel state and return the current entry signals."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        body = abs(close - open_price)
        self._body_ema = next_ema(self._body_ema, body, self._BODY_EMA_PERIOD)

        self._closes.append(close)
        center = (max(self._closes) + min(self._closes)) / 2.0
        self._distances.append(abs(close - center))
        bar_direction = 1 if close > open_price else -1 if close < open_price else 0

        signals = (False, False)
        if len(self._distances) == self.config.period:
            distance_sma = sum(self._distances) / self.config.period
            high_band = center + distance_sma
            low_band = center - distance_sma
            low_band_2 = center - distance_sma * 2.0
            if close < low_band and high < center:
                self._trend = -1
            elif close > high_band and low > center:
                self._trend = 1
            signals = band_scalper_signals(
                trend=self._trend,
                bar_direction=bar_direction,
                previous_bar_direction=self._previous_bar_direction,
                body=body,
                smoothed_body=self._body_ema,
                close=close,
                high_band=high_band,
                low_band_2=low_band_2,
                average_entry_price=self._average_entry_price(),
                take_percent=self.config.take_percent,
                bands_entry=self.config.bands_entry,
                double_body=self.config.double_body,
                allow_long=self.config.allow_long,
                allow_short=self.config.allow_short,
                counter_trend_entry=self.config.counter_trend_entry,
            )
        self._previous_bar_direction = bar_direction
        return signals

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size), round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._distances.clear()
        self._body_ema = None
        self._trend = None
        self._previous_bar_direction = 0
