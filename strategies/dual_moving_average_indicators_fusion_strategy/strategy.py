from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _ema_state(
    previous_state: int,
    previous_close: float,
    high: float,
    low: float,
    previous_high: float,
    previous_low: float,
    ema: float,
) -> int:
    """Return the persistent 2/20 EMA state from the source formula."""
    highest = max(high, previous_high)
    lowest = min(low, previous_low)
    reference = lowest if lowest > ema or highest < ema else highest
    if reference > previous_close:
        return -1
    if reference < previous_close:
        return 1
    return previous_state


def _apo_state(previous_state: int, short_ema: float, long_ema: float) -> int:
    """Return the persistent APO state, retaining the prior state at zero."""
    difference = short_ema - long_ema
    if difference > 0.0:
        return 1
    if difference < 0.0:
        return -1
    return previous_state


def _combined_signal(ema_state: int, apo_state: int, reverse: bool = False) -> int:
    """Return ``1`` for long, ``-1`` for short, or ``0`` for flat."""
    signal = ema_state if ema_state == apo_state and ema_state in (-1, 1) else 0
    return -signal if reverse else signal


class DualMovingAverageIndicatorsFusionStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    short_ema_length: PositiveInt = 10
    long_ema_length: PositiveInt = 20
    reverse: bool = False
    start_day: PositiveInt = 1
    start_month: PositiveInt = 1
    start_year: PositiveInt = 2005
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class DualMovingAverageIndicatorsFusionStrategy(Strategy):
    """Fuse the source EMA price state and APO state on 12-hour close bars."""

    def __init__(self, config: DualMovingAverageIndicatorsFusionStrategyConfig) -> None:
        super().__init__(config)
        if config.short_ema_length >= config.long_ema_length:
            raise ValueError("short_ema_length must be less than long_ema_length")
        try:
            start = datetime(
                config.start_year,
                config.start_month,
                config.start_day,
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError("start date is invalid") from exc

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._start_timestamp_ns = int(start.timestamp() * 1_000_000_000)
        self._ema = ExponentialMovingAverage(config.ema_length)
        self._short_ema = ExponentialMovingAverage(config.short_ema_length)
        self._long_ema = ExponentialMovingAverage(config.long_ema_length)
        self._ema_state_value = 0
        self._apo_state_value = 0
        self._previous_close: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        if signal is None or bar.ts_init <= self._start_timestamp_ns or self._has_pending_orders():
            return
        if signal == 0:
            if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
                self.config.instrument_id,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._set_position(OrderSide.BUY if signal == 1 else OrderSide.SELL)

    def _update_signal(self, bar: Bar) -> int | None:
        """Update all indicators and return the combined source signal when ready."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema.update_raw(close)
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)

        signal: int | None = None
        ready = self._ema.initialized and self._short_ema.initialized and self._long_ema.initialized
        if (
            ready
            and self._previous_close is not None
            and self._previous_high is not None
            and self._previous_low is not None
        ):
            self._ema_state_value = _ema_state(
                self._ema_state_value,
                self._previous_close,
                high,
                low,
                self._previous_high,
                self._previous_low,
                float(self._ema.value),
            )
            self._apo_state_value = _apo_state(
                self._apo_state_value,
                float(self._short_ema.value),
                float(self._long_ema.value),
            )
            signal = _combined_signal(
                self._ema_state_value,
                self._apo_state_value,
                self.config.reverse,
            )

        self._previous_close = close
        self._previous_high = high
        self._previous_low = low
        return signal

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _set_position(self, side: OrderSide) -> None:
        """Keep the requested side, closing the opposite side before entry."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        assert self.instrument is not None
        quantity = self.instrument.make_qty(self.config.order_quantity)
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
        self._ema.reset()
        self._short_ema.reset()
        self._long_ema.reset()
        self._ema_state_value = 0
        self._apo_state_value = 0
        self._previous_close = None
        self._previous_high = None
        self._previous_low = None
