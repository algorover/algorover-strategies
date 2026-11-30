from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
    """Wilder ATR with the same seed and recurrence as Pine ``ta.atr``."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous_close: float | None = None
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            self.value = (
                self.value * (self._period - 1) + true_range
            ) / self._period
        return self.value


class _SupertrendLine:
    """State machine matching the custom stop line in FMZ strategy 432335."""

    def __init__(self, atr_period: int, atr_multiplier: float) -> None:
        self._atr = _WilderAtr(atr_period)
        self._multiplier = atr_multiplier
        self._previous_close: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self.direction = 1
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        atr = self._atr.update(high, low, close)
        if atr is None:
            self._previous_close = close
            return None

        midpoint = (high + low) / 2.0
        long_stop = midpoint - self._multiplier * atr
        short_stop = midpoint + self._multiplier * atr
        previous_long = self._long_stop if self._long_stop is not None else long_stop
        previous_short = self._short_stop if self._short_stop is not None else short_stop

        if self._previous_close is not None:
            if self._previous_close > previous_long:
                long_stop = max(long_stop, previous_long)
            if self._previous_close < previous_short:
                short_stop = min(short_stop, previous_short)
            if self.direction == -1 and close > previous_short:
                self.direction = 1
            elif self.direction == 1 and close < previous_long:
                self.direction = -1

        self._long_stop = long_stop
        self._short_stop = short_stop
        self._previous_close = close
        self.value = long_stop if self.direction == 1 else short_stop
        return self.value


def _cross_signals(
    previous_close: float | None,
    previous_line: float | None,
    close: float,
    line: float,
) -> tuple[bool, bool]:
    """Return Pine crossover and crossunder signals for close versus the line."""
    if previous_close is None or previous_line is None:
        return False, False
    long_signal = close > line and previous_close <= previous_line
    short_signal = close < line and previous_close >= previous_line
    return long_signal, short_signal


class DualStrongTrendTrackingStopLossConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 1
    atr_multiplier: PositiveFloat = 3.0
    initial_stop_loss_percent: float = 3.0
    rsi_period: PositiveInt = 7
    trend_ema_period: PositiveInt = 200
    trade_size: PositiveFloat = 12.0
    warmup_days: PositiveInt = 200


class DualStrongTrendTrackingStopLoss(Strategy):
    """Custom Supertrend crossover strategy ported from FMZ strategy 432335.

    The source computes RSI and EMA display series, but neither series filters its
    orders. Entries therefore follow only close crossings of the custom Supertrend
    line. Each entry freezes the source stop line and a one-risk-unit profit target.
    """

    def __init__(self, config: DualStrongTrendTrackingStopLossConfig) -> None:
        super().__init__(config)
        if config.initial_stop_loss_percent < 0.0:
            raise ValueError("initial_stop_loss_percent must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._line = _SupertrendLine(
            int(config.atr_period),
            float(config.atr_multiplier),
        )
        self._previous_close: float | None = None
        self._previous_line: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None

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

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and self._bracket_hit(bar, is_long):
            self.close_all_positions(instrument_id, reduce_only=True)
            self._clear_bracket()
            is_long = False
            is_short = False

        signals = self._advance(bar)
        if signals is None or self._has_pending():
            return
        long_signal, short_signal, line, close = signals
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close, line)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close, line)

    def _advance(self, bar: Bar) -> tuple[bool, bool, float, float] | None:
        close = bar.close.as_double()
        line = self._line.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        if line is None:
            self._previous_close = close
            return None
        long_signal, short_signal = _cross_signals(
            self._previous_close,
            self._previous_line,
            close,
            line,
        )
        self._previous_close = close
        self._previous_line = line
        return long_signal, short_signal, line, close

    def _bracket_hit(self, bar: Bar, is_long: bool) -> bool:
        if self._stop_price is None or self._target_price is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._target_price
        return high >= self._stop_price or low <= self._target_price

    def _enter(self, side: OrderSide, close: float, line: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size))
        except ValueError:
            return
        risk = close - line
        self._stop_price = line
        self._target_price = close + risk
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _clear_bracket(self) -> None:
        self._stop_price = None
        self._target_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_bracket()
