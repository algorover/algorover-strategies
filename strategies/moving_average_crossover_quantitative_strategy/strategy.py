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


def fmz_signal(close: float, trend_ema: float, delta: float) -> str | None:
    """Return the direction selected by the executable PineScript conditions."""
    # The original ternaries reduce to these asymmetric delta thresholds.
    if close > trend_ema and delta > -5.0:
        return "LONG"
    if close < trend_ema and delta < 5.0:
        return "SHORT"
    return None


class MovingAverageCrossoverQuantitativeStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ EMA state strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    macd_length: PositiveInt = 9
    ema_length: PositiveInt = 13
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class MovingAverageCrossoverQuantitativeStrategy(Strategy):
    """Bar-based migration of FMZ strategy 436251."""

    def __init__(self, config: MovingAverageCrossoverQuantitativeStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_length)
        self.macd_signal_ema = ExponentialMovingAverage(config.macd_length)
        self.trend_ema = ExponentialMovingAverage(config.ema_length)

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
        self.trend_ema.update_raw(close)
        if self.fast_ema.initialized:
            self.macd_signal_ema.update_raw(self.fast_ema.value)
        if not (
            self.fast_ema.initialized
            and self.macd_signal_ema.initialized
            and self.trend_ema.initialized
        ):
            return
        if not trade or self._has_pending_orders():
            return

        action = fmz_signal(
            close,
            self.trend_ema.value,
            self.fast_ema.value - self.macd_signal_ema.value,
        )
        if action == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            self._reverse_to(OrderSide.BUY)
        elif action == "SHORT" and not self.portfolio.is_net_short(self.config.instrument_id):
            self._reverse_to(OrderSide.SELL)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reverse_to(self, side: OrderSide) -> None:
        assert self.instrument is not None
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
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
        self.fast_ema.reset()
        self.macd_signal_ema.reset()
        self.trend_ema.reset()
