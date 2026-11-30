"""FMZ 123-reversal and Ichimoku consensus strategy on completed hourly bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def reversal_next_state(
    *,
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
    previous_state: int,
) -> int:
    """Return the persistent 123-reversal state from the FMZ conditions."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast < slow
        and fast > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast > slow
        and fast < level
    ):
        return -1
    return previous_state


def ichimoku_next_state(
    *,
    close: float,
    displaced_span_a: float,
    span_b: float,
    previous_state: int,
) -> int:
    """Return the persistent source Ichimoku state with short precedence."""
    if close < displaced_span_a:
        return -1
    if close > span_b:
        return 1
    return previous_state


def consensus_signal(reversal_state: int, ichimoku_state: int, reverse: bool) -> int:
    """Return a long, short, or flat consensus signal, optionally reversed."""
    signal = reversal_state if reversal_state == ichimoku_state else 0
    return -signal if reverse else signal


class _RollingMean:
    """Maintain a bounded numeric window and emit its mean when full."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            return None
        return sum(self._values) / self._period


class _Stochastic:
    """Calculate Pine-compatible raw stochastic values over completed bars."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, close: float, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        lowest = min(self._lows)
        spread = max(self._highs) - lowest
        if spread == 0.0:
            return None
        return 100.0 * (close - lowest) / spread


class _DonchianMidpoint:
    """Maintain a high-low window and emit its midpoint when full."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class _SignalModel:
    """Reproduce both persistent FMZ sub-strategies and their consensus."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        conversion_period: int,
        base_period: int,
        lagging_span_2_period: int,
        displacement: int,
        trade_reverse: bool,
    ) -> None:
        self._level = level
        self._displacement = displacement
        self._base_period = base_period
        self._trade_reverse = trade_reverse
        self._stochastic = _Stochastic(length)
        self._fast_mean = _RollingMean(k_smoothing)
        self._slow_mean = _RollingMean(d_length)
        self._conversion = _DonchianMidpoint(conversion_period)
        self._base = _DonchianMidpoint(base_period)
        self._span_a = _DonchianMidpoint(lagging_span_2_period)
        self._closes: deque[float] = deque(maxlen=3)
        self._conversion_history: deque[float | None] = deque(maxlen=base_period + 1)
        self._base_history: deque[float | None] = deque(maxlen=base_period + 1)
        self._span_a_history: deque[float | None] = deque(maxlen=displacement + 1)
        self.reversal_state = 0
        self.ichimoku_state = 0

    def update(self, close: float, high: float, low: float) -> int:
        """Consume one completed bar and return the current consensus signal."""
        self._closes.append(close)
        raw = self._stochastic.update(close, high, low)
        fast = self._fast_mean.update(raw) if raw is not None else None
        slow = self._slow_mean.update(fast) if fast is not None else None

        conversion = self._conversion.update(high, low)
        base = self._base.update(high, low)
        span_a = self._span_a.update(high, low)
        self._conversion_history.append(conversion)
        self._base_history.append(base)
        self._span_a_history.append(span_a)

        if len(self._closes) == 3 and fast is not None and slow is not None:
            self.reversal_state = reversal_next_state(
                close_two_bars_ago=self._closes[0],
                previous_close=self._closes[1],
                close=self._closes[2],
                fast=fast,
                slow=slow,
                level=self._level,
                previous_state=self.reversal_state,
            )

        if (
            len(self._span_a_history) == self._displacement + 1
            and len(self._base_history) == self._base_period + 1
        ):
            displaced_span_a = self._span_a_history[0]
            displaced_conversion = self._conversion_history[0]
            displaced_base = self._base_history[0]
            if (
                displaced_span_a is not None
                and displaced_conversion is not None
                and displaced_base is not None
            ):
                span_b = (displaced_conversion + displaced_base) / 2.0
                self.ichimoku_state = ichimoku_next_state(
                    close=close,
                    displaced_span_a=displaced_span_a,
                    span_b=span_b,
                    previous_state=self.ichimoku_state,
                )

        return consensus_signal(
            self.reversal_state,
            self.ichimoku_state,
            self._trade_reverse,
        )


class DualMovingAverageReversalTrackingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_2_period: PositiveInt = 52
    displacement: PositiveInt = 26
    trade_reverse: bool = False
    trade_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class DualMovingAverageReversalTrackingStrategy(Strategy):
    """Trade only when the source reversal and Ichimoku states agree.

    A disagreement closes the current position. The FMZ source has no stop-loss
    or take-profit order and uses Pine's default fixed order quantity of one.
    """

    def __init__(self, config: DualMovingAverageReversalTrackingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._model = self._new_model()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._update_signal(bar)
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return
        if signal == 0:
            if self.portfolio.is_net_long(
                self.config.instrument_id
            ) or self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal == 1 and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
        elif signal == -1 and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)

    def _update_signal(self, bar: Bar) -> int:
        return self._model.update(
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        )

    def _enter(self, side: OrderSide) -> None:
        """Submit one fixed-size market entry in the requested direction."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(
                float(self.config.trade_quantity),
                round_down=True,
            )
        except ValueError:
            return
        self.submit_order(self.order_factory.market(self.instrument.id, side, quantity))

    def _new_model(self) -> _SignalModel:
        return _SignalModel(
            length=self.config.length,
            k_smoothing=self.config.k_smoothing,
            d_length=self.config.d_length,
            level=float(self.config.level),
            conversion_period=self.config.conversion_period,
            base_period=self.config.base_period,
            lagging_span_2_period=self.config.lagging_span_2_period,
            displacement=self.config.displacement,
            trade_reverse=self.config.trade_reverse,
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._model = self._new_model()
