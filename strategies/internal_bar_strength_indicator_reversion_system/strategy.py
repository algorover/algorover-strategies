from __future__ import annotations

from algorover_backtest_core.contingent_orders import contingent_orders
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class InternalBarStrengthIndicatorReversionSystemConfig(StrategyConfig, frozen=True, kw_only=True):
    """Configuration for the Internal Bar Strength reversion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_threshold: PositiveFloat = 5.0
    short_threshold: PositiveFloat = 99.0
    order_quantity: PositiveFloat = 100.0
    max_entries: PositiveInt = 5
    take_profit_ticks: PositiveInt = 10
    stop_loss_ticks: PositiveInt = 2
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


def _signal_for_bar(
    high: float,
    low: float,
    close: float,
    long_threshold: float,
    short_threshold: float,
) -> OrderSide | None:
    """Return the Pine-style IBS direction for one completed bar."""
    bar_range = high - low
    if bar_range == 0.0:
        return None

    ibs = (close - low) / bar_range * 100.0
    if ibs < long_threshold:
        return OrderSide.BUY
    if ibs > short_threshold:
        return OrderSide.SELL
    return None


def _protective_prices(
    reference_price: float,
    tick_size: float,
    side: OrderSide,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices for an entry reference price."""
    take_profit_offset = tick_size * take_profit_ticks
    stop_loss_offset = tick_size * stop_loss_ticks
    if side == OrderSide.BUY:
        return reference_price + take_profit_offset, reference_price - stop_loss_offset
    return reference_price - take_profit_offset, reference_price + stop_loss_offset


class InternalBarStrengthIndicatorReversionSystem(Strategy):
    """Trade extreme Internal Bar Strength values with tick-based bracket exits."""

    def __init__(self, config: InternalBarStrengthIndicatorReversionSystemConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.pending_side: OrderSide | None = None
        self.pending_reference_price: float | None = None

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

        side = _signal_for_bar(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            long_threshold=self.config.long_threshold,
            short_threshold=self.config.short_threshold,
        )
        if side is None:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        net_position = float(self.portfolio.net_position(self.config.instrument_id))
        if side == OrderSide.BUY and net_position < 0.0:
            self.pending_side = side
            self.pending_reference_price = bar.close.as_double()
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side == OrderSide.SELL and net_position > 0.0:
            self.pending_side = side
            self.pending_reference_price = bar.close.as_double()
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if abs(net_position) >= self.config.order_quantity * self.config.max_entries:
            return

        self._submit_entry(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        """Enter the pending opposite side after the existing position is flat."""
        if self.pending_side is None or self.pending_reference_price is None:
            return
        side = self.pending_side
        reference_price = self.pending_reference_price
        self.pending_side = None
        self.pending_reference_price = None
        self._submit_entry(side, reference_price)

    def _submit_entry(self, side: OrderSide, reference_price: float) -> None:
        """Submit one market entry with the source tick-distance exits attached."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity)
            tick_size = self.instrument.price_increment.as_double()
            take_profit, stop_loss = _protective_prices(
                reference_price=reference_price,
                tick_size=tick_size,
                side=side,
                take_profit_ticks=self.config.take_profit_ticks,
                stop_loss_ticks=self.config.stop_loss_ticks,
            )
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                tp_price=self.instrument.make_price(take_profit),
                sl_trigger_price=self.instrument.make_price(stop_loss),
                tp_post_only=False,
            )
        except ValueError as exc:
            self.log.warning(f"Unable to create IBS bracket order: {exc}")
            return

    def on_stop(self) -> None:
        self.pending_side = None
        self.pending_reference_price = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
