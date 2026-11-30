from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _cross_signals(
    previous_fast: float,
    previous_slow: float,
    previous_close: float,
    fast: float,
    slow: float,
    close: float,
) -> tuple[bool, bool]:
    """Return the source entry and exit crossover signals."""
    enter_long = previous_fast <= previous_slow and fast > slow
    exit_long = previous_close >= previous_fast and close < fast
    return enter_long, exit_long


class Ema1348TrendFollowingStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 13
    slow_ema_length: PositiveInt = 48
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 48


class Ema1348TrendFollowingStrategy(Strategy):
    """Trade the long-only EMA crossovers from FMZ strategy 430973.

    A fast EMA crossover above the slow EMA enters long. A close crossover
    below the fast EMA closes the long position. The source does not enable
    short entries and defines no independent stop-loss or take-profit.
    """

    def __init__(self, config: Ema1348TrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_close: float | None = None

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

        enter_long, exit_long, ready = self._update_indicators(bar)
        if not ready or self._has_pending_orders():
            return

        if exit_long and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            if not is_long and not is_short:
                self._enter_long()

    def _update_indicators(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Update both EMAs and return entry, exit, and readiness flags."""
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        fast = float(self._fast_ema.value)
        slow = float(self._slow_ema.value)
        initialized = self._fast_ema.initialized and self._slow_ema.initialized

        ready = initialized and self._previous_fast is not None
        enter_long = False
        exit_long = False
        if ready:
            assert self._previous_slow is not None
            assert self._previous_close is not None
            enter_long, exit_long = _cross_signals(
                self._previous_fast,
                self._previous_slow,
                self._previous_close,
                fast,
                slow,
                close,
            )

        self._previous_fast = fast
        self._previous_slow = slow
        self._previous_close = close
        return enter_long, exit_long, ready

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

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._previous_close = None
