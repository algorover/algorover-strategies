from __future__ import annotations

from dataclasses import dataclass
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


def ema_cross_direction(
    previous_fast: float,
    fast: float,
    previous_medium: float,
    medium: float,
) -> int:
    """Return 1 for a bullish cross, 2 for a bearish cross, or 0."""
    previous_below = previous_fast < previous_medium
    current_below = fast < medium
    if previous_below == current_below:
        return 0
    if fast > medium:
        return 1
    if fast < medium:
        return 2
    return 0


def macd_cross_direction(previous_histogram: float, histogram: float) -> int:
    """Replicate the FMZ histogram sign transition, including its zero behavior."""
    if (histogram < 0.0) == (previous_histogram < 0.0):
        return 0
    if histogram > 0.0:
        return 1
    if histogram < 0.0:
        return 2
    return 0


def entry_direction(
    ema_state: int,
    macd_state: int,
    macd_difference: float,
    bars_since_ema_cross: int,
    bars_since_macd_cross: int,
    cross_window_bars: int,
) -> int:
    """Return the FMZ entry direction after applying both recency checks."""
    if bars_since_ema_cross > cross_window_bars:
        return 0
    if bars_since_macd_cross > cross_window_bars:
        return 0
    if ema_state == 1 and macd_state == 1 and macd_difference >= 0.0:
        return 1
    if ema_state == 2 and macd_state == 2 and macd_difference < 0.0:
        return 2
    return 0


def stop_triggered(
    is_long: bool,
    entry_price: float,
    last_price: float,
    stop_loss_pct: float,
    reward_risk_ratio: float,
) -> bool:
    """Return whether the strict FMZ stop-loss or take-profit boundary fired."""
    stop_fraction = stop_loss_pct / 100.0
    take_fraction = stop_fraction * reward_risk_ratio
    if is_long:
        return (
            last_price < entry_price * (1.0 - stop_fraction)
            or last_price > entry_price * (1.0 + take_fraction)
        )
    return (
        last_price > entry_price * (1.0 + stop_fraction)
        or last_price < entry_price * (1.0 - take_fraction)
    )


@dataclass(frozen=True)
class _IndicatorValues:
    """Values needed to update crossover state for one completed bar."""

    previous_fast_ema: float
    fast_ema: float
    previous_medium_ema: float
    medium_ema: float
    previous_histogram: float
    histogram: float
    macd_difference: float


class _TripleEmaMacd:
    """Compute the three source EMAs and the MACD values incrementally."""

    def __init__(
        self,
        ema_fast_period: int,
        ema_medium_period: int,
        ema_slow_period: int,
        macd_fast_period: int,
        macd_slow_period: int,
        macd_signal_period: int,
    ) -> None:
        self.ema_fast = ExponentialMovingAverage(ema_fast_period)
        self.ema_medium = ExponentialMovingAverage(ema_medium_period)
        self.ema_slow = ExponentialMovingAverage(ema_slow_period)
        self.macd_fast = ExponentialMovingAverage(macd_fast_period)
        self.macd_slow = ExponentialMovingAverage(macd_slow_period)
        self.macd_signal = ExponentialMovingAverage(macd_signal_period)
        self._previous_fast_ema: float | None = None
        self._previous_medium_ema: float | None = None
        self._previous_histogram: float | None = None

    def update_raw(self, close: float) -> _IndicatorValues | None:
        """Update all indicators and return comparable current and prior values."""
        self.ema_fast.update_raw(close)
        self.ema_medium.update_raw(close)
        self.ema_slow.update_raw(close)
        self.macd_fast.update_raw(close)
        self.macd_slow.update_raw(close)

        if self.macd_fast.initialized and self.macd_slow.initialized:
            difference = self.macd_fast.value - self.macd_slow.value
            self.macd_signal.update_raw(difference)

        initialized = (
            self.ema_fast.initialized
            and self.ema_medium.initialized
            and self.ema_slow.initialized
            and self.macd_signal.initialized
        )
        if not initialized:
            return None

        difference = self.macd_fast.value - self.macd_slow.value
        histogram = difference - self.macd_signal.value
        if (
            self._previous_fast_ema is None
            or self._previous_medium_ema is None
            or self._previous_histogram is None
        ):
            self._previous_fast_ema = self.ema_fast.value
            self._previous_medium_ema = self.ema_medium.value
            self._previous_histogram = histogram
            return None

        values = _IndicatorValues(
            previous_fast_ema=self._previous_fast_ema,
            fast_ema=self.ema_fast.value,
            previous_medium_ema=self._previous_medium_ema,
            medium_ema=self.ema_medium.value,
            previous_histogram=self._previous_histogram,
            histogram=histogram,
            macd_difference=difference,
        )
        self._previous_fast_ema = self.ema_fast.value
        self._previous_medium_ema = self.ema_medium.value
        self._previous_histogram = histogram
        return values

    def reset(self) -> None:
        """Clear all compiled indicators and prior comparison values."""
        self.ema_fast.reset()
        self.ema_medium.reset()
        self.ema_slow.reset()
        self.macd_fast.reset()
        self.macd_slow.reset()
        self.macd_signal.reset()
        self._previous_fast_ema = None
        self._previous_medium_ema = None
        self._previous_histogram = None


class TripleEmaExodusConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ Triple EMA Exodus strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    cross_window_bars: PositiveInt = 4
    quantity: PositiveFloat = 0.016
    stop_loss_pct: PositiveFloat = 1.0
    reward_risk_ratio: PositiveFloat = 5.0
    ema_fast_period: PositiveInt = 8
    ema_medium_period: PositiveInt = 34
    ema_slow_period: PositiveInt = 89
    macd_fast_period: PositiveInt = 16
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    warmup_days: PositiveInt = 4


class TripleEmaExodus(Strategy):
    """Migrate the bidirectional bar behavior of FMZ strategy 301620."""

    def __init__(self, config: TripleEmaExodusConfig) -> None:
        super().__init__(config)
        if config.ema_fast_period >= config.ema_medium_period:
            raise ValueError("The fast EMA period must be less than the medium EMA period")
        if config.ema_medium_period >= config.ema_slow_period:
            raise ValueError("The medium EMA period must be less than the slow EMA period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("The MACD fast period must be less than the slow period")

        self.instrument: Instrument | None = None
        self.indicators = _TripleEmaMacd(
            config.ema_fast_period,
            config.ema_medium_period,
            config.ema_slow_period,
            config.macd_fast_period,
            config.macd_slow_period,
            config.macd_signal_period,
        )
        self.bar_index = 0
        self.ema_state = 0
        self.macd_state = 0
        self.last_ema_cross_index: int | None = None
        self.last_macd_cross_index: int | None = None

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
            self._update_signal_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        last_price = bar.close.as_double()
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        should_close = any(
            stop_triggered(
                position.is_long,
                float(position.avg_px_open),
                last_price,
                self.config.stop_loss_pct,
                self.config.reward_risk_ratio,
            )
            for position in positions
        )

        values = self._update_signal_state(last_price)
        if should_close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if values is None or positions or self._has_pending_orders():
            return
        if self.last_ema_cross_index is None or self.last_macd_cross_index is None:
            return

        direction = entry_direction(
            self.ema_state,
            self.macd_state,
            values.macd_difference,
            self.bar_index - self.last_ema_cross_index,
            self.bar_index - self.last_macd_cross_index,
            self.config.cross_window_bars,
        )
        if direction == 1:
            self._enter(OrderSide.BUY)
        elif direction == 2:
            self._enter(OrderSide.SELL)

    def _update_signal_state(self, close: float) -> _IndicatorValues | None:
        self.bar_index += 1
        values = self.indicators.update_raw(close)
        if values is None:
            return None

        ema_cross = ema_cross_direction(
            values.previous_fast_ema,
            values.fast_ema,
            values.previous_medium_ema,
            values.medium_ema,
        )
        if ema_cross:
            self.ema_state = ema_cross
            self.last_ema_cross_index = self.bar_index

        macd_cross = macd_cross_direction(values.previous_histogram, values.histogram)
        if macd_cross:
            self.macd_state = macd_cross
            self.last_macd_cross_index = self.bar_index
        return values

    def _has_pending_orders(self) -> bool:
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
            quantity = self.instrument.make_qty(self.config.quantity, round_down=True)
        except ValueError:
            self.log.warning(
                f"Configured order quantity is below the instrument minimum: {self.config.quantity}"
            )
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
        self.indicators.reset()
        self.bar_index = 0
        self.ema_state = 0
        self.macd_state = 0
        self.last_ema_cross_index = None
        self.last_macd_cross_index = None
