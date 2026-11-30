from __future__ import annotations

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


def signal_direction(
    close: float,
    price_ema: float,
    macd: float,
    macd_signal: float,
    rsi: float,
    rsi_signal: float,
) -> str | None:
    """Return the FMZ direction when all three strict comparisons agree."""
    if close > price_ema and macd > macd_signal and rsi > rsi_signal:
        return "LONG"
    if close < price_ema and macd < macd_signal and rsi < rsi_signal:
        return "SHORT"
    return None


class _Macd:
    """Calculate the source EMA-based MACD line and its EMA signal."""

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


class _Rsi:
    """Calculate PineScript RSI using Wilder-smoothed gains and losses."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.average_gain is not None and self.average_loss is not None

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
        else:
            assert self.average_gain is not None and self.average_loss is not None
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        self.value = self._current_value()

    def _current_value(self) -> float:
        """Return RSI while preserving rising, falling, and flat edge cases."""
        assert self.average_gain is not None and self.average_loss is not None
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        if self.average_gain == 0.0:
            return 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = 0.0


class TripleIndicatorCollisionConfig(StrategyConfig, frozen=True):
    """Configuration for the triple indicator collision strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    rsi_signal_length: PositiveInt = 20
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class TripleIndicatorCollision(Strategy):
    """Bar-based migration of FMZ strategy 440312."""

    def __init__(self, config: TripleIndicatorCollisionConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        self.instrument: Instrument | None = None
        self.price_ema = ExponentialMovingAverage(config.ema_length)
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.rsi = _Rsi(config.rsi_length)
        self.rsi_signal = ExponentialMovingAverage(config.rsi_signal_length)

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
        self.price_ema.update_raw(close)
        self.macd.update_raw(close)
        self.rsi.update_raw(close)
        if self.rsi.initialized:
            self.rsi_signal.update_raw(self.rsi.value)
        if not (
            self.price_ema.initialized
            and self.macd.initialized
            and self.rsi.initialized
            and self.rsi_signal.initialized
        ):
            return
        if not trade or self._has_pending_orders():
            return

        direction = signal_direction(
            close,
            self.price_ema.value,
            self.macd.line,
            self.macd.signal.value,
            self.rsi.value,
            self.rsi_signal.value,
        )
        if direction == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_entry(OrderSide.BUY, reverse=self.portfolio.is_net_short(self.config.instrument_id))
        elif direction == "SHORT" and not self.portfolio.is_net_short(self.config.instrument_id):
            self._submit_entry(OrderSide.SELL, reverse=self.portfolio.is_net_long(self.config.instrument_id))

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, *, reverse: bool) -> None:
        """Submit one unit when flat or two units for Pine-style reversal."""
        assert self.instrument is not None
        raw_quantity = self.config.order_quantity * (2.0 if reverse else 1.0)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {raw_quantity}")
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
        self.price_ema.reset()
        self.macd.reset()
        self.rsi.reset()
        self.rsi_signal.reset()
