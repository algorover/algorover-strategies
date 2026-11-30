from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class Candle:
    """Minimal closed-candle values needed for the next signal."""

    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class DojiEntrySignal:
    """Stop-entry prices produced by a closed Doji candle."""

    buy_stop: float
    sell_stop: float


def doji_entry_signal(
    *,
    previous: Candle | None,
    current: Candle,
    doji_size: float,
) -> DojiEntrySignal | None:
    """Translate the Pine candle expressions without adding filters."""
    current_range = current.high - current.low
    if abs(current.open - current.close) > current_range * doji_size:
        return None

    previous_is_long = False
    previous_range = 0.0
    if previous is not None:
        previous_range = previous.high - previous.low
        if previous_range > 0.0:
            previous_is_long = abs(previous.close - previous.open) / previous_range > 0.6

    if previous is not None and previous_is_long and previous_range > current_range:
        return DojiEntrySignal(buy_stop=current.high, sell_stop=current.low)
    if previous is None:
        return DojiEntrySignal(buy_stop=current.high, sell_stop=current.low)
    return DojiEntrySignal(
        buy_stop=max(current.high, previous.high),
        sell_stop=min(current.low, previous.low),
    )


def fixed_exit_prices(
    *,
    entry_price: float,
    is_long: bool,
    tick_size: float,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices for a filled entry."""
    profit_offset = take_profit_ticks * tick_size
    loss_offset = stop_loss_ticks * tick_size
    if is_long:
        return entry_price + profit_offset, entry_price - loss_offset
    return entry_price - profit_offset, entry_price + loss_offset


class DojiStopBracketFlipConfig(StrategyConfig, frozen=True):
    """Configuration for FMZ strategy 440857."""

    instrument_id: InstrumentId
    bar_type: BarType
    use_stop_loss_take_profit: bool = True
    take_profit_ticks: PositiveInt = 200
    stop_loss_ticks: PositiveInt = 200
    doji_size: PositiveFloat = 0.05
    warmup_days: PositiveInt = 1


class DojiStopBracketFlip(Strategy):
    """Place opposing Doji stop entries and source-compatible price exits."""

    def __init__(self, config: DojiStopBracketFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous: Candle | None = None
        self._entry_orders: list = []
        self._exit_orders: list = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._previous = self._candle(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        current = self._candle(bar)
        signal = doji_entry_signal(
            previous=self._previous,
            current=current,
            doji_size=float(self.config.doji_size),
        )
        self._previous = current
        if signal is None:
            return
        if self.cache.positions_open(instrument_id=self.config.instrument_id):
            return

        # Reusing the Pine entry IDs replaces an older unfilled Doji pair.
        self._cancel_orders(self._entry_orders)
        try:
            quantity = self.instrument.make_qty(1.0)
            buy_trigger = self.instrument.make_price(signal.buy_stop)
            sell_trigger = self.instrument.make_price(signal.sell_stop)
        except ValueError:
            return

        buy_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            trigger_price=buy_trigger,
            tags=["DOJI_ENTRY"],
        )
        sell_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=sell_trigger,
            tags=["DOJI_ENTRY"],
        )
        self._entry_orders = [buy_order, sell_order]
        self.submit_order(buy_order)
        self.submit_order(sell_order)

    def on_order_filled(self, event) -> None:
        entry = next(
            (order for order in self._entry_orders if order.client_order_id == event.client_order_id),
            None,
        )
        if entry is not None:
            self._cancel_orders([order for order in self._entry_orders if order is not entry])
            self._entry_orders = []
            self._submit_exits(event)
            return

        exit_order = next(
            (order for order in self._exit_orders if order.client_order_id == event.client_order_id),
            None,
        )
        if exit_order is not None:
            self._cancel_orders([order for order in self._exit_orders if order is not exit_order])
            self._exit_orders = []

    def _submit_exits(self, event) -> None:
        """Submit the Pine tick-based exits after the entry fill price is known."""
        if self.instrument is None:
            return
        is_long = event.order_side == OrderSide.BUY
        take_profit, stop_loss = fixed_exit_prices(
            entry_price=event.last_px.as_double(),
            is_long=is_long,
            tick_size=self.instrument.price_increment.as_double(),
            take_profit_ticks=int(self.config.take_profit_ticks),
            stop_loss_ticks=int(self.config.stop_loss_ticks),
        )
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        try:
            quantity = self.instrument.make_qty(event.last_qty.as_double())
            tp_price = self.instrument.make_price(take_profit)
            sl_price = self.instrument.make_price(stop_loss)
        except ValueError:
            return

        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=tp_price,
            reduce_only=True,
            tags=["DOJI_TAKE_PROFIT"],
        )
        self._exit_orders = [take_profit_order]
        self.submit_order(take_profit_order)
        if not self.config.use_stop_loss_take_profit:
            return

        stop_loss_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=sl_price,
            reduce_only=True,
            tags=["DOJI_STOP_LOSS"],
        )
        self._exit_orders.append(stop_loss_order)
        self.submit_order(stop_loss_order)

    def _cancel_orders(self, orders: list) -> None:
        """Cancel active members of a manually managed OCA pair."""
        for order in orders:
            if not order.is_closed:
                self.cancel_order(order)

    @staticmethod
    def _candle(bar: Bar) -> Candle:
        return Candle(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous = None
        self._entry_orders = []
        self._exit_orders = []
