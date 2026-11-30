from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Sma:
    """Maintain a Pine-compatible rolling arithmetic mean."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _PineEma:
    """Seed an EMA with an SMA, then apply Pine's recursive update."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed = _Sma(period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = self._seed.update(value)
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.reset()
        self.value = None


class _PineAtr:
    """Calculate Pine ATR as Wilder's moving average of true range."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self._seed = _Sma(period)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if self.value is None:
            self.value = self._seed.update(true_range)
        else:
            self.value = (
                (self.period - 1.0) * self.value + true_range
            ) / self.period
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self._seed.reset()
        self.value = None


class _Supertrend:
    """Track TradingView Supertrend bands and its signed direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr = _PineAtr(atr_period)
        self.factor = factor
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        atr = self.atr.update(high, low, close)
        if atr is None:
            self.previous_close = close
            return None

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        previous_upper = self.upper_band
        previous_lower = self.lower_band
        if previous_upper is not None and self.previous_close is not None:
            if upper >= previous_upper and self.previous_close <= previous_upper:
                upper = previous_upper
        if previous_lower is not None and self.previous_close is not None:
            if lower <= previous_lower and self.previous_close >= previous_lower:
                lower = previous_lower

        if self.supertrend is None or previous_upper is None:
            direction = 1
        elif self.supertrend == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self.upper_band = upper
        self.lower_band = lower
        self.direction = direction
        self.supertrend = lower if direction < 0 else upper
        self.previous_close = close
        return direction

    def reset(self) -> None:
        self.atr.reset()
        self.previous_close = None
        self.upper_band = None
        self.lower_band = None
        self.supertrend = None
        self.direction = None


class _Stochastic:
    """Calculate Pine Stochastic K, smoothed K, and smoothed D."""

    def __init__(self, period_k: int, smooth_k: int, period_d: int) -> None:
        self.period_k = period_k
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._smooth_k = _Sma(smooth_k)
        self._smooth_d = _Sma(period_d)
        self.previous_k: float | None = None
        self.previous_d: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float | None, float | None, bool, bool]:
        """Return smoothed K, D, crossover, and crossunder for one bar."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) > self.period_k:
            self._highs.popleft()
            self._lows.popleft()
        if len(self._highs) < self.period_k:
            return None, None, False, False

        highest = max(self._highs)
        lowest = min(self._lows)
        spread = highest - lowest
        raw_k = 0.0 if spread == 0.0 else 100.0 * (close - lowest) / spread
        k = self._smooth_k.update(raw_k)
        d = self._smooth_d.update(k) if k is not None else None
        crossed_over = (
            k is not None
            and d is not None
            and self.previous_k is not None
            and self.previous_d is not None
            and k > d
            and self.previous_k <= self.previous_d
        )
        crossed_under = (
            k is not None
            and d is not None
            and self.previous_k is not None
            and self.previous_d is not None
            and k < d
            and self.previous_k >= self.previous_d
        )
        if k is not None and d is not None:
            self.previous_k = k
            self.previous_d = d
        return k, d, crossed_over, crossed_under

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._smooth_k.reset()
        self._smooth_d.reset()
        self.previous_k = None
        self.previous_d = None


@dataclass(frozen=True)
class _Signal:
    """Describe an entry signal and its source-bar protective prices."""

    side: OrderSide
    stop_price: float
    take_price: float


class _SignalState:
    """Combine EMA trend, Supertrend, Stochastic cross, and Pine edge state."""

    def __init__(
        self,
        reward_risk_ratio: float,
        atr_period: int,
        supertrend_factor: float,
        stochastic_k_period: int,
        stochastic_k_smoothing: int,
        stochastic_d_smoothing: int,
        ema_periods: tuple[int, int, int, int],
    ) -> None:
        self.reward_risk_ratio = reward_risk_ratio
        self.emas = tuple(_PineEma(period) for period in ema_periods)
        self.supertrend = _Supertrend(atr_period, supertrend_factor)
        self.stochastic = _Stochastic(
            stochastic_k_period,
            stochastic_k_smoothing,
            stochastic_d_smoothing,
        )
        self.edge = 0.0

    def update(self, high: float, low: float, close: float) -> _Signal | None:
        """Return an entry with stop and target, or None, for one closed bar."""
        ema_values = tuple(ema.update(close) for ema in self.emas)
        direction = self.supertrend.update(high, low, close)
        k, d, crossed_over, crossed_under = self.stochastic.update(
            high,
            low,
            close,
        )
        previous_edge = self.edge
        if crossed_over:
            self.edge = high
        elif crossed_under:
            self.edge = low
        elif k is not None and d is not None and k > d:
            self.edge = max(previous_edge, high)
        elif k is not None and d is not None and k < d:
            self.edge = min(previous_edge, low)

        if any(value is None for value in ema_values):
            return None
        ema1, ema2, ema3, ema4 = ema_values
        trend_upper = ema1 > ema2 and ema3 > ema4
        trend_lower = ema1 < ema2 and ema3 < ema4
        if trend_upper and direction is not None and direction < 0 and crossed_over:
            risk = close - previous_edge
            return _Signal(
                OrderSide.BUY,
                previous_edge,
                close + risk * self.reward_risk_ratio,
            )
        if trend_lower and direction is not None and direction > 0 and crossed_under:
            risk = previous_edge - close
            return _Signal(
                OrderSide.SELL,
                previous_edge,
                close - risk * self.reward_risk_ratio,
            )
        return None

    def reset(self) -> None:
        for ema in self.emas:
            ema.reset()
        self.supertrend.reset()
        self.stochastic.reset()
        self.edge = 0.0


class MomentumBreakoutTrendFollowingConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reward_risk_ratio: PositiveFloat = 1.5
    risk_percent: PositiveFloat = 1.0
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    stochastic_k_period: PositiveInt = 8
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_smoothing: PositiveInt = 3
    ema1_period: PositiveInt = 25
    ema2_period: PositiveInt = 50
    ema3_period: PositiveInt = 100
    ema4_period: PositiveInt = 200
    warmup_days: PositiveInt = 1


class MomentumBreakoutTrendFollowing(Strategy):
    """Trade flat-only momentum breaks with source-derived stop and target prices."""

    def __init__(self, config: MomentumBreakoutTrendFollowingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            reward_risk_ratio=config.reward_risk_ratio,
            atr_period=config.atr_period,
            supertrend_factor=config.supertrend_factor,
            stochastic_k_period=config.stochastic_k_period,
            stochastic_k_smoothing=config.stochastic_k_smoothing,
            stochastic_d_smoothing=config.stochastic_d_smoothing,
            ema_periods=(
                config.ema1_period,
                config.ema2_period,
                config.ema3_period,
                config.ema4_period,
            ),
        )
        self._pending_signal: _Signal | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update(bar)
        if signal is None or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return
        quantity = self._risk_quantity(bar.close.as_double(), signal.stop_price)
        if quantity is None:
            return
        self._pending_signal = signal
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=signal.side,
                quantity=quantity,
            ),
        )

    def _update(self, bar: Bar) -> _Signal | None:
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _risk_quantity(self, close: float, stop: float):
        """Return exchange-sized quantity using current account equity and stop risk."""
        assert self.instrument is not None
        distance = abs(stop - close)
        if distance == 0.0:
            return None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            return None
        balance = account.balance_total(self.instrument.quote_currency)
        equity = balance.as_double()
        raw_quantity = equity / distance / 100.0 * self.config.risk_percent
        try:
            return self.instrument.make_qty(raw_quantity)
        except ValueError:
            return None

    def on_position_opened(self, event: PositionOpened) -> None:
        """Place independent reduce-only exits from the source signal-bar prices."""
        if event.instrument_id != self.config.instrument_id:
            return
        if self.instrument is None or self._pending_signal is None:
            return
        signal = self._pending_signal
        exit_side = OrderSide.SELL if event.entry == OrderSide.BUY else OrderSide.BUY
        try:
            stop_price = self.instrument.make_price(signal.stop_price)
            take_price = self.instrument.make_price(signal.take_price)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.quantity,
                trigger_price=stop_price,
                reduce_only=True,
            ),
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=event.quantity,
                price=take_price,
                reduce_only=True,
            ),
        )

    def on_position_closed(self, event: PositionClosed) -> None:
        """Cancel the sibling protective order after either exit closes the position."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._pending_signal = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_signal = None
