from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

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
    """Return the next EMA value using the source recurrence."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return previous + alpha * (value - previous)


def entry_signal(
    *,
    previous_close: float,
    ema: float,
    previous_up_band: bool,
    previous_down_band: bool,
    previous_up_channel: float,
    previous_low_channel: float,
) -> tuple[bool, bool]:
    """Return ``(enter_long, enter_short)`` from the lagged FMZ conditions."""
    enter_long = (
        previous_close > ema
        and previous_up_band
        and previous_close > previous_up_channel
    )
    enter_short = (
        previous_close < ema
        and previous_down_band
        and previous_close < previous_low_channel
    )
    return enter_long, enter_short


def trailing_level(
    *,
    side: int,
    previous_extreme: float | None,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    trailing_permille: float,
    multiplier: float,
) -> tuple[float, float]:
    """Return ``(extreme, stop)`` for a long side of 1 or short side of -1."""
    distance = bar_open * trailing_permille / 1000.0 * multiplier
    if side == 1:
        extreme = bar_low if previous_extreme is None else max(previous_extreme, bar_low)
        return extreme, extreme - distance
    if side == -1:
        extreme = bar_high if previous_extreme is None else min(previous_extreme, bar_high)
        return extreme, extreme + distance
    raise ValueError("side must be 1 or -1")


def exit_signal(
    *,
    side: int,
    close: float,
    previous_close: float | None,
    stop: float,
    previous_stop: float | None,
) -> bool:
    """Return whether the close crossed the adaptive stop in the exit direction."""
    if previous_close is None or previous_stop is None or stop <= 0.0:
        return False
    if side == 1:
        return close <= stop and previous_close >= previous_stop
    if side == -1:
        return close >= stop and previous_close <= previous_stop
    return False


class Trade01HighLowChannelMaConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ high-low channel and EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 260
    ema_period: PositiveInt = 240
    allocation_percent: PositiveFloat = 5.0
    trailing_permille: PositiveFloat = 60.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 14


class Trade01HighLowChannelMa(Strategy):
    """Trade lagged channel breakouts and close on an adaptive trailing cross.

    Signals are evaluated at each hourly bar close. Channel and band values are
    shifted by one bar exactly as in the source. The source sizing percentage is
    retained in the configuration, while ``trade_size`` supplies the executable
    base-asset quantity required by the target engine.
    """

    def __init__(self, config: Trade01HighLowChannelMaConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up_values: deque[float] = deque(maxlen=config.channel_length)
        self._low_values: deque[float] = deque(maxlen=config.channel_length)
        self._ema: float | None = None
        self._ema_samples = 0
        self._previous_bar: Bar | None = None
        self._previous_up_channel: float | None = None
        self._previous_low_channel: float | None = None
        self._previous_up_band = False
        self._previous_down_band = False
        self._day_key: tuple[int, int] | None = None
        self._day_open: float | None = None
        self._long_extreme: float | None = None
        self._short_extreme: float | None = None
        self._trailing_stop: float | None = None
        self._liquidation_multiplier = 1.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start, None, 0, None, None)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_close = (
            self._previous_bar.close.as_double() if self._previous_bar is not None else None
        )
        enter_long, enter_short = self._update_signal(bar)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if enter_long and not is_long:
            self._long_extreme = bar.low.as_double()
            if is_short:
                self.close_all_positions(self.config.instrument_id)
            self._enter(OrderSide.BUY)
            return
        if enter_short and not is_short:
            self._short_extreme = bar.high.as_double()
            if is_long:
                self.close_all_positions(self.config.instrument_id)
            self._enter(OrderSide.SELL)
            return

        if not is_long and not is_short:
            self._liquidation_multiplier = 1.0
            self._trailing_stop = None
            return

        self._liquidation_multiplier = max(0.5, self._liquidation_multiplier - 0.1)
        side = 1 if is_long else -1
        previous_stop = self._trailing_stop
        previous_extreme = self._long_extreme if is_long else self._short_extreme
        extreme, stop = trailing_level(
            side=side,
            previous_extreme=previous_extreme,
            bar_open=bar.open.as_double(),
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            trailing_permille=float(self.config.trailing_permille),
            multiplier=self._liquidation_multiplier,
        )
        if is_long:
            self._long_extreme = extreme
        else:
            self._short_extreme = extreme
        self._trailing_stop = stop
        if exit_signal(
            side=side,
            close=bar.close.as_double(),
            previous_close=previous_close,
            stop=stop,
            previous_stop=previous_stop,
        ):
            self.close_all_positions(self.config.instrument_id)

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Advance bar state and return the current ``(long, short)`` entries."""
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = (timestamp.year, timestamp.timetuple().tm_yday)
        if day_key != self._day_key:
            self._day_key = day_key
            self._day_open = bar.open.as_double()

        enter_long = False
        enter_short = False
        previous = self._previous_bar
        if previous is not None and self._day_open is not None:
            previous_close = previous.close.as_double()
            self._ema = next_ema(self._ema, previous_close, self.config.ema_period)
            self._ema_samples += 1
            ema = self._ema
            previous_up_channel = self._previous_up_channel
            previous_low_channel = self._previous_low_channel
            if (
                self._ema_samples >= self.config.ema_period
                and len(self._up_values) >= self.config.channel_length
                and ema is not None
                and previous_up_channel is not None
                and previous_low_channel is not None
            ):
                enter_long, enter_short = entry_signal(
                    previous_close=previous_close,
                    ema=ema,
                    previous_up_band=self._previous_up_band,
                    previous_down_band=self._previous_down_band,
                    previous_up_channel=previous_up_channel,
                    previous_low_channel=previous_low_channel,
                )

            self._up_values.append(
                previous.high.as_double() - previous_close + self._day_open,
            )
            self._low_values.append(
                previous.low.as_double() - previous_close + self._day_open,
            )
            self._previous_up_channel = max(self._up_values)
            self._previous_low_channel = min(self._low_values)
            current_range = bar.high.as_double() - bar.low.as_double()
            previous_range = previous.high.as_double() - previous.low.as_double()
            median = (bar.high.as_double() + bar.low.as_double()) * 0.5
            self._previous_up_band = (
                median > previous.high.as_double() and current_range > previous_range
            )
            self._previous_down_band = (
                median < previous.low.as_double() and current_range > previous_range
            )

        self._previous_bar = bar
        return enter_long, enter_short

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
            quantity = self.instrument.make_qty(float(self.config.trade_size), True)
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
        self.close_all_positions(self.config.instrument_id)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._up_values.clear()
        self._low_values.clear()
        self._ema = None
        self._ema_samples = 0
        self._previous_bar = None
        self._previous_up_channel = None
        self._previous_low_channel = None
        self._previous_up_band = False
        self._previous_down_band = False
        self._day_key = None
        self._day_open = None
        self._long_extreme = None
        self._short_extreme = None
        self._trailing_stop = None
        self._liquidation_multiplier = 1.0
