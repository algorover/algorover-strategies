from __future__ import annotations

from collections import deque
from datetime import timedelta
from decimal import Decimal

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


def crossed_above(
    previous_left: float,
    previous_right: float,
    left: float,
    right: float,
) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def crossed_below(
    previous_left: float,
    previous_right: float,
    left: float,
    right: float,
) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left >= previous_right and left < right


def signal_actions(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    recent_rsi: tuple[float, ...],
    rsi_oversold: float,
    rsi_overbought: float,
) -> tuple[bool, bool]:
    """Return the source long-entry and long-close decisions for one completed bar."""
    was_oversold = any(value <= rsi_oversold for value in recent_rsi)
    was_overbought = any(value >= rsi_overbought for value in recent_rsi)
    enter_long = crossed_above(previous_macd, previous_signal, macd, signal) and was_oversold
    close_long = crossed_below(previous_macd, previous_signal, macd, signal) and was_overbought
    return enter_long, close_long


class _Rsi:
    """Reproduce PineScript RSI using Wilder's moving average recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
            self.initialized = True
        else:
            self.average_gain += (gain - self.average_gain) / self.period
            self.average_loss += (loss - self.average_loss) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0
        elif self.average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class _Macd:
    """Calculate the MACD line and its EMA signal from close prices."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdRsiCrossoverConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ MACD and RSI crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    rsi_oversold: PositiveInt = 35
    rsi_overbought: PositiveInt = 80
    rsi_length: PositiveInt = 14
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40


class MacdRsiCrossoverStrategy(Strategy):
    """Bar-based migration of FMZ strategy 439758."""

    def __init__(self, config: MacdRsiCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")

        self.instrument: Instrument | None = None
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_length)
        self.rsi = _Rsi(config.rsi_length)
        self.recent_rsi: deque[float] = deque(maxlen=6)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.macd.update_raw(close)
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self.recent_rsi.append(self.rsi.value)
        if not self.macd.initialized or not self.recent_rsi:
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return

        enter_long, close_long = signal_actions(
            previous_macd=previous_macd,
            previous_signal=previous_signal,
            macd=macd,
            signal=signal,
            recent_rsi=tuple(self.recent_rsi),
            rsi_oversold=float(self.config.rsi_oversold),
            rsi_overbought=float(self.config.rsi_overbought),
        )
        if close_long and self.portfolio.is_net_long(self.config.instrument_id):
            if not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not self.portfolio.is_net_long(self.config.instrument_id):
            if not self._has_pending_orders():
                self._enter()

    def _enter(self) -> None:
        assert self.instrument is not None
        quantity_value = Decimal(str(self.config.order_quantity))
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {quantity_value}")
            return
        if quantity.as_double() <= 0.0:
            self.log.warning("Configured order quantity rounds to zero")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.rsi.reset()
        self.recent_rsi.clear()
        self.previous_macd = None
        self.previous_signal = None
