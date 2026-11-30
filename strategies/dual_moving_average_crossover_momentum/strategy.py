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


def histogram_direction(
    previous_histogram: float,
    histogram: float,
    previous_direction: str | None,
) -> str | None:
    """Return the FMZ direction from positive MACD histogram momentum."""
    if histogram == previous_histogram:
        return previous_direction
    if histogram > 0.0 and histogram > previous_histogram:
        return "LONG"
    if histogram > 0.0 and histogram < previous_histogram:
        return "SHORT"
    return None


class _Macd:
    """Calculate MACD values using the source strategy's default EMA modes."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        self.fast = ExponentialMovingAverage(fast_length)
        self.slow = ExponentialMovingAverage(slow_length)
        self.signal = ExponentialMovingAverage(signal_length)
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


class DualMovingAverageCrossoverMomentumConfig(StrategyConfig, frozen=True):
    """Configuration for the positive-histogram momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40


class DualMovingAverageCrossoverMomentum(Strategy):
    """Bar-based migration of FMZ strategy 432356."""

    def __init__(self, config: DualMovingAverageCrossoverMomentumConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        self.instrument: Instrument | None = None
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_length)
        self.previous_histogram: float | None = None
        self.previous_direction: str | None = None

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
        self.macd.update_raw(bar.close.as_double())
        if not self.macd.initialized:
            return

        histogram = self.macd.line - self.macd.signal.value
        previous_histogram = self.previous_histogram
        self.previous_histogram = histogram
        if previous_histogram is None:
            return

        direction = histogram_direction(
            previous_histogram,
            histogram,
            self.previous_direction,
        )
        self.previous_direction = direction
        if not trade or direction is None or self._has_pending_orders():
            return
        if direction == self._position_direction():
            return
        self._submit_direction(direction)

    def _position_direction(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_direction(self, direction: str) -> None:
        """Submit one entry unit, or two units when reversing a fixed-size position."""
        assert self.instrument is not None
        multiplier = 2.0 if self._position_direction() is not None else 1.0
        try:
            quantity = self.instrument.make_qty(
                self.config.order_quantity * multiplier,
                round_down=True,
            )
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        self.previous_histogram = None
        self.previous_direction = None
