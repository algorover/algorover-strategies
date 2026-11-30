from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def long_entry_signal(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    ema: float,
    sma: float,
) -> bool:
    """Return the source long signal without adding confirmation filters."""
    return crossover(previous_macd, previous_signal, macd, signal) and sma < ema


def take_profit_levels(entry_price: float, first_pct: float, second_pct: float) -> tuple[float, float]:
    """Return the two limit prices derived from the average entry price."""
    return (
        entry_price * (1.0 + first_pct / 100.0),
        entry_price * (1.0 + second_pct / 100.0),
    )


def atr_stop_price(entry_reference: float, atr: float, multiplier: float) -> float:
    """Return the source stop level captured from the latest entry signal."""
    return entry_reference - multiplier * atr


class _PineEma:
    """Reproduce the recursive EMA function embedded in the source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if not self.initialized:
            self.value = value
            self.initialized = True
            return
        smoothing = 2.0 / (self.period + 1.0)
        self.value += smoothing * (value - self.value)

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False


class _PineSma:
    """Reproduce the source cumulative SMA after a complete period."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if self.initialized:
            self.value = sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _SelectableAverage:
    """Provide the source-selectable SMA or recursive EMA interface."""

    def __init__(self, period: int, *, simple: bool) -> None:
        self.average = _PineSma(period) if simple else _PineEma(period)

    @property
    def initialized(self) -> bool:
        return self.average.initialized

    @property
    def value(self) -> float:
        return self.average.value

    def update_raw(self, value: float) -> None:
        self.average.update_raw(value)

    def reset(self) -> None:
        self.average.reset()


class _PineMacd:
    """Reproduce the source MACD with independently selectable average types."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        *,
        simple_oscillator: bool,
        simple_signal: bool,
    ) -> None:
        self.fast = _SelectableAverage(fast_period, simple=simple_oscillator)
        self.slow = _SelectableAverage(slow_period, simple=simple_oscillator)
        self.signal = _SelectableAverage(signal_period, simple=simple_signal)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.value = self.fast.value - self.slow.value
        self.signal.update_raw(self.value)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.value = 0.0


class _PineAtr:
    """Reproduce the recursive ATR function embedded in the source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.previous_close is not None

    def update_raw(self, high: float, low: float, close: float) -> None:
        if self.previous_close is None:
            true_range = high - low
            self.value = true_range
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
            self.value += (true_range - self.value) / self.period
        self.previous_close = close

    def reset(self) -> None:
        self.value = 0.0
        self.previous_close = None


class MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig(
    StrategyConfig,
    frozen=True,
):
    """Configuration preserving the representable FMZ source parameters."""

    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 34
    fast_length: PositiveInt = 3
    slow_length: PositiveInt = 5
    signal_smoothing: PositiveInt = 2
    simple_oscillator: bool = False
    simple_signal: bool = True
    take_profit_1_pct: PositiveFloat = 1.0
    take_profit_1_qty_pct: PositiveFloat = 10.0
    take_profit_2_pct: PositiveFloat = 5.0
    take_profit_2_qty_pct: PositiveFloat = 50.0
    stop_multiplier: PositiveFloat = 2.2
    atr_period: PositiveInt = 17
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 55


class MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLoss(Strategy):
    """Bar-based migration of FMZ strategy 431237."""

    def __init__(
        self,
        config: MacdMovingAverageCrossoverTrendFollowingStrategyWithTrailingStopLossConfig,
    ) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.take_profit_1_pct >= config.take_profit_2_pct:
            raise ValueError("The first take-profit level must be below the second level")
        total_exit_pct = config.take_profit_1_qty_pct + config.take_profit_2_qty_pct
        if total_exit_pct >= 100.0:
            raise ValueError("Partial take-profit quantities must leave a trailing remainder")

        self.instrument: Instrument | None = None
        self.ribbon_ema = _PineEma(config.ribbon_period)
        self.ribbon_sma = _PineSma(config.ribbon_period)
        self.macd = _PineMacd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
            simple_oscillator=config.simple_oscillator,
            simple_signal=config.simple_signal,
        )
        self.atr = _PineAtr(config.atr_period)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.active_stop: float | None = None
        self.take_profit_1: float | None = None
        self.take_profit_2: float | None = None
        self.entry_quantity: float | None = None
        self.first_profit_taken = False
        self.second_profit_taken = False
        self.entry_submitted = False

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
        high = bar.high.as_double()
        low = bar.low.as_double()

        if trade and self._is_long() and not self._has_pending_orders():
            self._synchronize_entry_fill()
            self._process_exits(close, high)
        elif trade and not self._is_long() and self.entry_submitted and not self._has_pending_orders():
            self._clear_position_state()

        self.ribbon_ema.update_raw(close)
        self.ribbon_sma.update_raw(close)
        self.macd.update_raw(close)
        self.atr.update_raw(high, low, close)
        if not self.ribbon_sma.initialized or not self.macd.initialized:
            return

        macd = self.macd.value
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return

        signal_active = long_entry_signal(
            previous_macd=previous_macd,
            previous_signal=previous_signal,
            macd=macd,
            signal=signal,
            ema=self.ribbon_ema.value,
            sma=self.ribbon_sma.value,
        )
        if not signal_active:
            return

        self.active_stop = atr_stop_price(close, self.atr.value, self.config.stop_multiplier)
        if not self._is_long() and not self._has_pending_orders():
            self._enter_long()

    def _is_long(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _synchronize_entry_fill(self) -> None:
        """Capture the fill so percentage exits use the original position size."""
        if not self.entry_submitted or self.entry_quantity is not None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        self.entry_quantity = position.quantity.as_double()
        self.take_profit_1, self.take_profit_2 = take_profit_levels(
            position.avg_px_open,
            self.config.take_profit_1_pct,
            self.config.take_profit_2_pct,
        )

    def _process_exits(self, close: float, high: float) -> None:
        """Apply intrabar limit profits and the source close-based stop rule."""
        if self.entry_quantity is None:
            return
        if not self.first_profit_taken and self.take_profit_1 is not None and high >= self.take_profit_1:
            self._reduce_long(self.config.take_profit_1_qty_pct)
            self.first_profit_taken = True
        if not self.second_profit_taken and self.take_profit_2 is not None and high >= self.take_profit_2:
            self._reduce_long(self.config.take_profit_2_qty_pct)
            self.second_profit_taken = True
        if self.active_stop is not None and close < self.active_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _reduce_long(self, percentage: float) -> None:
        assert self.instrument is not None
        assert self.entry_quantity is not None
        try:
            quantity = self.instrument.make_qty(
                self.entry_quantity * percentage / 100.0,
                round_down=True,
            )
        except ValueError:
            self.log.warning(f"Calculated reduction quantity is invalid: {percentage}")
            return
        if quantity.as_double() <= 0.0:
            self.log.warning("Calculated reduction quantity is zero")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated order quantity is invalid: {self.config.order_quantity}")
            return
        if quantity.as_double() <= 0.0:
            self.log.warning("Calculated order quantity is zero")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_submitted = True

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_position_state(self) -> None:
        self.active_stop = None
        self.take_profit_1 = None
        self.take_profit_2 = None
        self.entry_quantity = None
        self.first_profit_taken = False
        self.second_profit_taken = False
        self.entry_submitted = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ribbon_ema.reset()
        self.ribbon_sma.reset()
        self.macd.reset()
        self.atr.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._clear_position_state()
