from __future__ import annotations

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


def daily_prediction(
    current_close: float,
    previous_close: float,
    previous_prediction: OrderSide | None,
    threshold: float,
) -> OrderSide | None:
    """Return the persistent Pine direction from two completed daily closes."""
    if previous_close == 0.0:
        return previous_prediction
    confidence = (current_close - previous_close) / previous_close
    if confidence > threshold:
        return OrderSide.BUY
    if confidence < -threshold:
        return OrderSide.SELL
    return previous_prediction


class TrumpBollingerEmaCandlestickStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving every trading input and numeric FMZ default."""

    instrument_id: InstrumentId
    bar_type: BarType
    filter_fractals: bool = True
    threshold: PositiveFloat = 0.0001
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class TrumpBollingerEmaCandlestickStrategy(Strategy):
    """Trade FMZ 428616 using its persistent daily close-change direction."""

    def __init__(self, config: TrumpBollingerEmaCandlestickStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.previous_close: float | None = None
        self.prediction: OrderSide | None = None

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
            self._process_bar(data, submit_order=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, submit_order=True)

    def _process_bar(self, bar: Bar, submit_order: bool) -> None:
        close = bar.close.as_double()
        if self.previous_close is None:
            self.previous_close = close
            return

        self.prediction = daily_prediction(
            close,
            self.previous_close,
            self.prediction,
            self.config.threshold,
        )
        self.previous_close = close
        if submit_order and self.prediction is not None:
            self._enter_direction(self.prediction)

    def _enter_direction(self, side: OrderSide) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if any(
            (side == OrderSide.BUY and position.is_long)
            or (side == OrderSide.SELL and position.is_short)
            for position in positions
        ):
            return

        # Pine strategy.entry reverses an opposing position and opens the fixed default size.
        opposing_quantity = sum(
            position.quantity.as_double()
            for position in positions
            if (side == OrderSide.BUY and position.is_short)
            or (side == OrderSide.SELL and position.is_long)
        )
        try:
            quantity = self.instrument.make_qty(
                self.config.trade_size + opposing_quantity,
                round_down=True,
            )
        except ValueError:
            self.log.warning("The configured trade size is below the instrument minimum")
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
        self.previous_close = None
        self.prediction = None
