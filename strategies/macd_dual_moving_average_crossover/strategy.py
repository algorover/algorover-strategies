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
    """Return the FMZ crossover direction, with long evaluated first."""
    if crossover(previous_macd, previous_signal, macd, signal):
        return "LONG"
    if crossunder(previous_macd, previous_signal, macd, signal):
        return "SHORT"
    return None


def exit_levels(
    signal_close: float,
    previous_low: float,
    previous_high: float,
    reward_multiplier: float,
    direction: str,
) -> tuple[float, float]:
    """Return the source stop and limit pair for a new entry.

    The FMZ code applies the long-side target formula to both directions. The
    returned tuple is ``(stop_price, limit_price)``.
    """
    stop = previous_low if direction == "LONG" else previous_high
    limit = signal_close + (signal_close - previous_low) * reward_multiplier
    return stop, limit


class _Macd:
    """Compute the PineScript EMA-based MACD line and signal line."""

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


class MacdDualMovingAverageCrossoverConfig(StrategyConfig, frozen=True):
    """Configuration for the daily MACD crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    reward_multiplier: PositiveFloat = 4.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40


class MacdDualMovingAverageCrossover(Strategy):
    """Bar-based migration of FMZ strategy 451030."""

    def __init__(self, config: MacdDualMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("MACD fast period must be less than slow period")

        self.instrument: Instrument | None = None
        self.macd = _Macd(config.fast_period, config.slow_period, config.signal_period)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.previous_low: float | None = None
        self.previous_high: float | None = None
        self.active_stop: float | None = None
        self.active_limit: float | None = None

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
        low = bar.low.as_double()
        high = bar.high.as_double()
        if trade:
            self._exit_if_triggered(low, high)

        self.macd.update_raw(close)
        if self.macd.initialized:
            macd = self.macd.line
            signal = self.macd.signal.value
            if (
                trade
                and self.previous_macd is not None
                and self.previous_signal is not None
                and self.previous_low is not None
                and self.previous_high is not None
                and not self._has_pending_orders()
            ):
                direction = signal_direction(
                    self.previous_macd,
                    self.previous_signal,
                    macd,
                    signal,
                )
                if direction is not None:
                    self._handle_entry(
                        direction,
                        close,
                        self.previous_low,
                        self.previous_high,
                    )
            self.previous_macd = macd
            self.previous_signal = signal

        self.previous_low = low
        self.previous_high = high

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _handle_entry(
        self,
        direction: str,
        close: float,
        previous_low: float,
        previous_high: float,
    ) -> None:
        position = self._position()
        if position == direction:
            return
        if position != "FLAT":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.active_stop, self.active_limit = exit_levels(
            close,
            previous_low,
            previous_high,
            self.config.reward_multiplier,
            direction,
        )
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._enter(side)

    def _exit_if_triggered(self, low: float, high: float) -> None:
        position = self._position()
        if position == "FLAT":
            return
        if self.active_stop is None or self.active_limit is None:
            return
        if position == "LONG":
            triggered = low <= self.active_stop or high >= self.active_limit
        else:
            triggered = high >= self.active_stop or low <= self.active_limit
        if triggered and not self._has_pending_orders():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
            quantity = self.instrument.make_qty(self.config.trade_size)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.trade_size}")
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
        self.macd.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.previous_low = None
        self.previous_high = None
        self.active_stop = None
        self.active_limit = None
