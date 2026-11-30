from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossover_signal(
    previous_close: float,
    previous_fast_ema: float,
    close: float,
    open_price: float,
    fast_ema: float,
    slow_ema: float,
) -> int:
    """Return the FMZ entry direction: 1 for long, -1 for short, or 0."""
    crossed_above = close > fast_ema and previous_close <= previous_fast_ema
    crossed_below = close < fast_ema and previous_close >= previous_fast_ema
    if crossed_above and slow_ema < fast_ema and close > open_price:
        return 1
    if crossed_below and slow_ema > fast_ema and close < open_price:
        return -1
    return 0


def _stop_price(direction: int, close: float, atr: float, multiplier: float) -> float:
    """Return the ATR stop level plotted by the FMZ source."""
    if direction == 1:
        return close - multiplier * atr
    if direction == -1:
        return close + multiplier * atr
    raise ValueError("direction must be 1 or -1")


class _WilderAtr:
    """Calculate TradingView-style ATR with Wilder's moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if not self.initialized:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
                self.initialized = True
        else:
            self.value = (
                (self.value * (self.period - 1)) + true_range
            ) / self.period
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._previous_close = None
        self._seed.clear()


class EmaIntradayScalpingStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 15
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 16


class EmaIntradayScalpingStrategy(Strategy):
    """Trade close-to-fast-EMA crosses filtered by EMA order and candle body.

    A qualifying bullish bar opens or reverses long, while a qualifying bearish
    bar opens or reverses short. The ATR stop is fixed from the signal bar and
    evaluated against each subsequent bar's range.
    """

    def __init__(self, config: EmaIntradayScalpingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._previous_close: float | None = None
        self._previous_fast_ema: float | None = None
        self._active_stop: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_close = self._previous_close
        previous_fast_ema = self._previous_fast_ema
        fast, slow, atr, ready = self._update_indicators(bar)
        if not ready or previous_close is None or previous_fast_ema is None:
            return
        if self._has_pending_orders() or self._stop_was_hit(bar):
            return

        close = bar.close.as_double()
        direction = _crossover_signal(
            previous_close=previous_close,
            previous_fast_ema=previous_fast_ema,
            close=close,
            open_price=bar.open.as_double(),
            fast_ema=fast,
            slow_ema=slow,
        )
        if direction == 1:
            self._reverse_to(OrderSide.BUY, _stop_price(1, close, atr, self.config.atr_multiplier))
        elif direction == -1:
            self._reverse_to(OrderSide.SELL, _stop_price(-1, close, atr, self.config.atr_multiplier))

    def _update_indicators(self, bar: Bar) -> tuple[float, float, float, bool]:
        """Update all source indicators and retain values needed for crossing."""
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        atr = self._atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        ready = (
            self._fast_ema.initialized
            and self._slow_ema.initialized
            and self._atr.initialized
        )
        self._previous_close = close
        self._previous_fast_ema = fast
        return fast, slow, atr, ready

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_was_hit(self, bar: Bar) -> bool:
        """Close a position when its fixed ATR stop lies inside the bar range."""
        if self._active_stop is None:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        hit = (is_long and bar.low.as_double() <= self._active_stop) or (
            is_short and bar.high.as_double() >= self._active_stop
        )
        if not hit:
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._active_stop = None
        return True

    def _reverse_to(self, side: OrderSide, stop_price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_on_side = is_long if side == OrderSide.BUY else is_short
        if already_on_side:
            return

        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._active_stop = stop_price

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._atr.reset()
        self._previous_close = None
        self._previous_fast_ema = None
        self._active_stop = None
