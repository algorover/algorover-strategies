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


def fmz_signal(macd_line: float, signal_line: float, is_long: bool) -> str | None:
    """Return the action selected by the two executable PineScript conditions."""
    if macd_line > signal_line and not is_long:
        return "ENTER_LONG"
    if macd_line < signal_line and is_long:
        return "EXIT_LONG"
    return None


class MacdTrendPredictionStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for the zero-lag MACD trend prediction strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 70


class MacdTrendPredictionStrategy(Strategy):
    """Bar-based migration of the long-only FMZ strategy 430860."""

    def __init__(self, config: MacdTrendPredictionStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast length must be less than slow length")
        self.instrument: Instrument | None = None
        self.fast_ema_a = ExponentialMovingAverage(config.fast_length)
        self.fast_ema_b = ExponentialMovingAverage(config.fast_length)
        self.slow_ema_a = ExponentialMovingAverage(config.slow_length)
        self.slow_ema_b = ExponentialMovingAverage(config.slow_length)
        self.signal_ema_a = ExponentialMovingAverage(config.signal_length)
        self.signal_ema_b = ExponentialMovingAverage(config.signal_length)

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

        # Each second EMA consumes the current first EMA value, matching Pine's DEMA series.
        self.fast_ema_a.update_raw(close)
        self.fast_ema_b.update_raw(self.fast_ema_a.value)
        self.slow_ema_a.update_raw(close)
        self.slow_ema_b.update_raw(self.slow_ema_a.value)
        fast_dema = (2.0 * self.fast_ema_a.value) - self.fast_ema_b.value
        slow_dema = (2.0 * self.slow_ema_a.value) - self.slow_ema_b.value
        macd_line = fast_dema - slow_dema
        self.signal_ema_a.update_raw(macd_line)
        self.signal_ema_b.update_raw(self.signal_ema_a.value)

        if not self._indicators_initialized():
            return
        signal_line = (2.0 * self.signal_ema_a.value) - self.signal_ema_b.value
        if not trade or self._has_pending_orders():
            return

        action = fmz_signal(macd_line, signal_line, self._is_long())
        if action == "ENTER_LONG":
            self._submit_entry()
        elif action == "EXIT_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _indicators_initialized(self) -> bool:
        return all(
            indicator.initialized
            for indicator in (
                self.fast_ema_a,
                self.fast_ema_b,
                self.slow_ema_a,
                self.slow_ema_b,
                self.signal_ema_a,
                self.signal_ema_b,
            )
        )

    def _is_long(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self) -> None:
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
        for indicator in (
            self.fast_ema_a,
            self.fast_ema_b,
            self.slow_ema_a,
            self.slow_ema_b,
            self.signal_ema_a,
            self.signal_ema_b,
        ):
            indicator.reset()
