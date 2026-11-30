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


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def signal_direction(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
) -> str | None:
    """Return the PineScript crossover direction for the completed bar."""
    if crossover(previous_macd, previous_signal, macd, signal):
        return "LONG"
    if crossunder(previous_macd, previous_signal, macd, signal):
        return "SHORT"
    return None


def initial_long_levels(
    entry_price: float,
    stop_loss_percent: float,
    take_profit_percent: float,
    trailing_stop_percent: float,
) -> tuple[float, float, float]:
    """Return fixed stop, target, and immediately active trailing stop levels."""
    fixed_stop = entry_price * (1.0 - stop_loss_percent / 100.0)
    target = entry_price * (1.0 + take_profit_percent / 100.0)
    trailing_stop = entry_price * (1.0 - trailing_stop_percent / 100.0)
    return fixed_stop, target, trailing_stop


def evaluate_long_bar(
    *,
    low: float,
    high: float,
    fixed_stop: float,
    target: float,
    trailing_stop: float,
    trailing_stop_percent: float,
) -> tuple[bool, float]:
    """Return the exit decision and the trailing stop for the next bar.

    The current bar is first checked against levels known before that bar. Its
    high can only raise the trailing stop used by later bars, avoiding an
    unknowable intrabar path assumption from OHLC data.
    """
    active_stop = max(fixed_stop, trailing_stop)
    if low <= active_stop or high >= target:
        return True, trailing_stop
    next_trailing_stop = max(
        trailing_stop,
        high * (1.0 - trailing_stop_percent / 100.0),
    )
    return False, next_trailing_stop


class _Macd:
    """Reproduce PineScript ta.macd with exponential moving averages."""

    def __init__(self, fast_length: int, slow_length: int, signal_smoothing: int) -> None:
        self.fast = ExponentialMovingAverage(fast_length)
        self.slow = ExponentialMovingAverage(slow_length)
        self.signal = ExponentialMovingAverage(signal_smoothing)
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


class MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ MACD crossover and long risk controls."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 2.0
    trailing_stop_percent: PositiveFloat = 1.5
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 18


class MacdMultiIntervalDynamicStopLossTakeProfitTradingSystem(Strategy):
    """Bar-based migration of FMZ strategy 473353."""

    def __init__(
        self,
        config: MacdMultiIntervalDynamicStopLossTakeProfitTradingSystemConfig,
    ) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        for name, value in (
            ("stop loss", config.stop_loss_percent),
            ("take profit", config.take_profit_percent),
            ("trailing stop", config.trailing_stop_percent),
        ):
            if value >= 100.0:
                raise ValueError(f"The {name} percentage must be less than one hundred")

        self.instrument: Instrument | None = None
        self.macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
        )
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.pending_direction: str | None = None
        self.fixed_stop: float | None = None
        self.target: float | None = None
        self.trailing_stop: float | None = None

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
        if trade:
            self._synchronize_entry_fill()
            self._evaluate_open_long(bar)

        close = bar.close.as_double()
        self.macd.update_raw(close)
        if not self.macd.initialized:
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or previous_macd is None or previous_signal is None:
            return
        if self._has_pending_orders():
            return

        direction = signal_direction(previous_macd, previous_signal, macd, signal)
        position = self._position()
        if direction == "LONG" and position != "LONG":
            self._submit_entry(OrderSide.BUY, reversing=position == "SHORT")
        elif direction == "SHORT" and position != "SHORT":
            self._clear_long_levels()
            self._submit_entry(OrderSide.SELL, reversing=position == "LONG")

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _synchronize_entry_fill(self) -> None:
        if self.pending_direction is None:
            return
        position = self._position()
        if position != self.pending_direction:
            return
        if position == "LONG":
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if not positions:
                return
            self.fixed_stop, self.target, self.trailing_stop = initial_long_levels(
                positions[0].avg_px_open,
                self.config.stop_loss_percent,
                self.config.take_profit_percent,
                self.config.trailing_stop_percent,
            )
        else:
            self._clear_long_levels()
        self.pending_direction = None

    def _evaluate_open_long(self, bar: Bar) -> None:
        if self._position() != "LONG" or self._has_pending_orders():
            return
        if self.fixed_stop is None or self.target is None or self.trailing_stop is None:
            return
        should_exit, next_trailing_stop = evaluate_long_bar(
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            fixed_stop=self.fixed_stop,
            target=self.target,
            trailing_stop=self.trailing_stop,
            trailing_stop_percent=self.config.trailing_stop_percent,
        )
        self.trailing_stop = next_trailing_stop
        if should_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_long_levels()

    def _submit_entry(self, side: OrderSide, *, reversing: bool) -> None:
        assert self.instrument is not None
        multiplier = 2.0 if reversing else 1.0
        try:
            quantity = self.instrument.make_qty(
                self.config.trade_size * multiplier,
                round_down=True,
            )
        except ValueError:
            self.log.warning("Configured order quantity is invalid for the instrument")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self.pending_direction = "LONG" if side == OrderSide.BUY else "SHORT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_long_levels(self) -> None:
        self.fixed_stop = None
        self.target = None
        self.trailing_stop = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.pending_direction = None
        self._clear_long_levels()
