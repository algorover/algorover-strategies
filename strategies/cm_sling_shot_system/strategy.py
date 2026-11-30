from __future__ import annotations

from datetime import timedelta
from typing import Literal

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


Signal = Literal["LONG", "SHORT"]


def sling_shot_signal(
    previous_close: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
) -> Signal | None:
    """Return the FMZ order direction for a conservative entry condition."""
    if fast_ema > slow_ema and previous_close < fast_ema and close > fast_ema:
        return "SHORT"
    if fast_ema < slow_ema and previous_close > fast_ema and close < fast_ema:
        return "LONG"
    return None


class CmSlingShotSystemConfig(StrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ strategy 361675."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 38
    slow_period: PositiveInt = 62
    quantity: PositiveFloat = 0.01
    warmup_days: PositiveInt = 1


class CmSlingShotSystem(Strategy):
    """Run the bar-close Sling Shot entries from FMZ strategy 361675."""

    def __init__(self, config: CmSlingShotSystemConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.previous_close: float | None = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        prior_close = self.previous_close
        self._update_indicators(close)
        if (
            prior_close is None
            or not self.fast_ema.initialized
            or not self.slow_ema.initialized
            or self._has_pending_orders()
        ):
            return

        signal = sling_shot_signal(
            prior_close,
            close,
            self.fast_ema.value,
            self.slow_ema.value,
        )
        if signal is not None:
            self._enter(signal)

    def _update_indicators(self, close: float) -> None:
        """Update both EMAs and retain the prior source-bar close."""
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.previous_close = close

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, signal: Signal) -> None:
        """Enter the source side, adding open quantity only for a reversal."""
        assert self.instrument is not None
        position = self._open_position()
        if position is not None:
            already_targeted = position.is_long if signal == "LONG" else position.is_short
            if already_targeted:
                return

        target_quantity = float(self.config.quantity)
        if position is not None:
            target_quantity += position.quantity.as_double()

        try:
            quantity = self.instrument.make_qty(target_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Order quantity is below the instrument minimum: {target_quantity}")
            return

        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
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
        self.slow_ema.reset()
        self.previous_close = None
