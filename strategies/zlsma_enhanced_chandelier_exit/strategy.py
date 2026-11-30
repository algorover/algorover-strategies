from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _linear_regression(values: deque[float], offset: int) -> float | None:
    """Return the Pine ``ta.linreg`` endpoint for a full oldest-first window."""
    length = len(values)
    if length == 0:
        return None
    x_mean = (length - 1) / 2.0
    y_mean = sum(values) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    if denominator == 0.0:
        return y_mean
    slope = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(values)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def _evaluate_signals(
    direction: int | None,
    prior_direction: int | None,
    close: float,
    zlsma: float,
    rvol: float,
    rvol_threshold: float,
) -> tuple[bool, bool, bool, bool]:
    """Return buy, sell, exit-long, and exit-short flags in source order."""
    buy = (
        direction == 1
        and prior_direction == -1
        and close > zlsma
        and rvol > rvol_threshold
    )
    sell = (
        direction == -1
        and prior_direction == 1
        and close < zlsma
        and rvol > rvol_threshold
    )
    return buy, sell, close < zlsma, close > zlsma


@dataclass(frozen=True)
class _SignalSnapshot:
    buy: bool
    sell: bool
    exit_long: bool
    exit_short: bool
    entry_stop: float | None
    zlsma: float | None
    rvol: float | None


class _SignalState:
    """Reproduce Pine bar-close indicator state without engine dependencies."""

    def __init__(
        self,
        atr_period: int,
        atr_multiplier: float,
        use_close_extremums: bool,
        zlsma_length: int,
        zlsma_offset: int,
        rvol_length: int,
        rvol_threshold: float,
    ) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_close_extremums = use_close_extremums
        self.zlsma_length = zlsma_length
        self.zlsma_offset = zlsma_offset
        self.rvol_threshold = rvol_threshold
        self._extremum_highs: deque[float] = deque(maxlen=atr_period)
        self._extremum_lows: deque[float] = deque(maxlen=atr_period)
        self._true_ranges: deque[float] = deque(maxlen=atr_period)
        self._source: deque[float] = deque(maxlen=zlsma_length)
        self._lsma: deque[float] = deque(maxlen=zlsma_length)
        self._volumes: deque[float] = deque(maxlen=rvol_length)
        self._swing_highs: deque[float] = deque(maxlen=5)
        self._swing_lows: deque[float] = deque(maxlen=5)
        self._atr: float | None = None
        self._prior_close: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction: int | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> _SignalSnapshot:
        prior_close = self._prior_close
        prior_long_stop = self._long_stop
        prior_short_stop = self._short_stop
        prior_direction = self._direction

        true_range = high - low
        if prior_close is not None:
            true_range = max(true_range, abs(high - prior_close), abs(low - prior_close))
        self._true_ranges.append(true_range)
        if self._atr is None and len(self._true_ranges) == self.atr_period:
            self._atr = sum(self._true_ranges) / self.atr_period
        elif self._atr is not None:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        extremum_high = close if self.use_close_extremums else high
        extremum_low = close if self.use_close_extremums else low
        self._extremum_highs.append(extremum_high)
        self._extremum_lows.append(extremum_low)
        if self._atr is not None and len(self._extremum_highs) == self.atr_period:
            atr_distance = self.atr_multiplier * self._atr
            long_stop = max(self._extremum_highs) - atr_distance
            short_stop = min(self._extremum_lows) + atr_distance
            if prior_long_stop is not None and prior_close is not None and prior_close > prior_long_stop:
                long_stop = max(long_stop, prior_long_stop)
            if prior_short_stop is not None and prior_close is not None and prior_close < prior_short_stop:
                short_stop = min(short_stop, prior_short_stop)
            self._long_stop = long_stop
            self._short_stop = short_stop

            if prior_direction is None:
                if close > short_stop:
                    self._direction = 1
                elif close < long_stop:
                    self._direction = -1
            elif prior_short_stop is not None and close > prior_short_stop:
                self._direction = 1
            elif prior_long_stop is not None and close < prior_long_stop:
                self._direction = -1

        self._source.append(close)
        zlsma: float | None = None
        if len(self._source) == self.zlsma_length:
            lsma = _linear_regression(self._source, self.zlsma_offset)
            assert lsma is not None
            self._lsma.append(lsma)
            if len(self._lsma) == self.zlsma_length:
                lsma2 = _linear_regression(self._lsma, self.zlsma_offset)
                assert lsma2 is not None
                zlsma = 2.0 * lsma - lsma2

        self._volumes.append(volume)
        rvol = None
        if len(self._volumes) == self._volumes.maxlen:
            average_volume = sum(self._volumes) / len(self._volumes)
            rvol = volume / average_volume if average_volume != 0.0 else float("nan")

        self._swing_highs.append(high)
        self._swing_lows.append(low)
        buy = sell = exit_long = exit_short = False
        entry_stop = None
        if zlsma is not None and rvol is not None:
            buy, sell, exit_long, exit_short = _evaluate_signals(
                self._direction,
                prior_direction,
                close,
                zlsma,
                rvol,
                self.rvol_threshold,
            )
            if buy:
                entry_stop = min(self._swing_lows)
            elif sell:
                entry_stop = max(self._swing_highs)

        self._prior_close = close
        return _SignalSnapshot(
            buy=buy,
            sell=sell,
            exit_long=exit_long,
            exit_short=exit_short,
            entry_stop=entry_stop,
            zlsma=zlsma,
            rvol=rvol,
        )

    def reset(self) -> None:
        self.__init__(
            atr_period=self.atr_period,
            atr_multiplier=self.atr_multiplier,
            use_close_extremums=self.use_close_extremums,
            zlsma_length=self.zlsma_length,
            zlsma_offset=self.zlsma_offset,
            rvol_length=self._volumes.maxlen or 1,
            rvol_threshold=self.rvol_threshold,
        )


class ZlsmaEnhancedChandelierExitConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 1
    atr_multiplier: PositiveFloat = 2.0
    use_close_extremums: bool = True
    zlsma_length: PositiveInt = 50
    zlsma_offset: int = 0
    rvol_length: PositiveInt = 20
    rvol_threshold: PositiveFloat = 1.5
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class ZlsmaEnhancedChandelierExit(Strategy):
    """Bidirectional Chandelier reversal strategy with ZLSMA and RVOL.

    Pine places each stop entry on the already favorable side of the market:
    the long stop is the five-bar low and the short stop is the five-bar high.
    Such orders activate immediately in Pine, so the bar engine submits the
    equivalent market order when the bar-close signal is observed.
    """

    def __init__(self, config: ZlsmaEnhancedChandelierExitConfig) -> None:
        super().__init__(config)
        if config.zlsma_offset < 0 or config.zlsma_offset >= config.zlsma_length:
            raise ValueError("zlsma_offset must be in [0, zlsma_length)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            atr_period=int(config.atr_period),
            atr_multiplier=float(config.atr_multiplier),
            use_close_extremums=config.use_close_extremums,
            zlsma_length=int(config.zlsma_length),
            zlsma_offset=config.zlsma_offset,
            rvol_length=int(config.rvol_length),
            rvol_threshold=float(config.rvol_threshold),
        )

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snapshot = self._advance(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if snapshot.buy:
            self._enter(OrderSide.BUY, reversing=is_short)
        elif snapshot.sell:
            self._enter(OrderSide.SELL, reversing=is_long)
        elif snapshot.exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif snapshot.exit_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> _SignalSnapshot:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, reversing: bool) -> None:
        assert self.instrument is not None
        raw_quantity = float(self.config.order_quantity) * (2.0 if reversing else 1.0)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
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
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
