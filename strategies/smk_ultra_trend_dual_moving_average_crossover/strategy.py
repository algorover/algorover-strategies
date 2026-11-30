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


def crossover(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def fmz_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    position: str,
) -> str | None:
    """Return the executable long-only action produced by the FMZ source."""
    if position == "FLAT" and crossover(previous_fast, previous_slow, fast, slow):
        return "ENTER_LONG"
    # The source closes entry ID "sell", but its only entry ID is "Buy".
    # Pine therefore leaves the long position open on a bearish crossover.
    return None


class SmkUltraTrendDualMovingAverageCrossoverConfig(StrategyConfig, frozen=True):
    """Configuration for the SMK Ultra Trend dual-EMA strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 5
    slow_period: PositiveInt = 20
    pivot_length: PositiveInt = 5
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class SmkUltraTrendDualMovingAverageCrossover(Strategy):
    """Bar-based migration of the executable rules in FMZ strategy 452282."""

    def __init__(self, config: SmkUltraTrendDualMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("Fast EMA period must be less than slow EMA period")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None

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
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return

        fast = self.fast_ema.value
        slow = self.slow_ema.value
        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self.previous_fast = fast
        self.previous_slow = slow
        if not trade or previous_fast is None or previous_slow is None:
            return
        if self._has_pending_orders():
            return

        action = fmz_signal(previous_fast, previous_slow, fast, slow, self._position())
        if action == "ENTER_LONG":
            self._enter_long()

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.previous_fast = None
        self.previous_slow = None
