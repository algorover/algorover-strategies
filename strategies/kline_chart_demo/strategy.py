from __future__ import annotations

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class KLineChartDemoConfig(StrategyConfig, frozen=True):
    """Configuration for the candle-direction long signal demo."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_amount: PositiveFloat = 1.5


def _candle_signal(open_price: float, close_price: float) -> str | None:
    """Return the FMZ signal name for one completed candle, or None for a doji."""
    if close_price > open_price:
        return "long"
    if close_price < open_price:
        return "closelong"
    return None


def _close_amount(signal_amount: float, net_position: float) -> float | None:
    """Return a reduce-only close amount without reversing an existing long."""
    if net_position <= 0.0:
        return None
    return min(signal_amount, net_position)


class KLineChartDemo(Strategy):
    """Open long on bullish candles and close long on bearish candles."""

    def __init__(self, config: KLineChartDemoConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        signal = _candle_signal(bar.open.as_double(), bar.close.as_double())
        if signal == "long":
            self._submit_amount(OrderSide.BUY, float(self.config.signal_amount), reduce_only=False)
        elif signal == "closelong":
            net_position = float(self.portfolio.net_position(self.config.instrument_id))
            amount = _close_amount(float(self.config.signal_amount), net_position)
            if amount is not None:
                self._submit_amount(OrderSide.SELL, amount, reduce_only=True)

    def _submit_amount(self, side: OrderSide, amount: float, reduce_only: bool) -> None:
        """Submit the signal amount using the instrument quantity precision."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(amount, round_down=True)
        except ValueError:
            self.log.warning(f"Signal amount is below the instrument minimum: {amount}")
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=reduce_only,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.config.bar_type)
