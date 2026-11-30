from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class InsideBarSetup:
    """Price levels produced by one completed inside-bar pattern."""

    side: OrderSide
    entry: float
    stop_loss: float
    take_profit: float


class InsideBarMomentumConfig(StrategyConfig, frozen=True):
    """Configuration for the inside-bar stop-entry strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_entry_fraction: NonNegativeFloat = 0.10
    stop_loss_fraction: NonNegativeFloat = 0.20
    take_profit_fraction: NonNegativeFloat = 0.80
    risk_fraction: NonNegativeFloat = 0.02
    warmup_days: PositiveInt = 2


def calculate_inside_bar_setup(
    previous_open: float,
    previous_high: float,
    previous_low: float,
    previous_close: float,
    current_high: float,
    current_low: float,
    stop_entry_fraction: float,
    stop_loss_fraction: float,
    take_profit_fraction: float,
) -> InsideBarSetup | None:
    """Return entry and exit levels when the current bar is strictly inside."""

    if not (previous_high > current_high and previous_low < current_low):
        return None
    previous_range = previous_high - previous_low
    if previous_range <= 0.0:
        return None
    if previous_open < previous_close:
        return InsideBarSetup(
            side=OrderSide.BUY,
            entry=previous_high + previous_range * stop_entry_fraction,
            stop_loss=previous_high - previous_range * stop_loss_fraction,
            take_profit=previous_high + previous_range * take_profit_fraction,
        )
    if previous_open > previous_close:
        return InsideBarSetup(
            side=OrderSide.SELL,
            entry=previous_low - previous_range * stop_entry_fraction,
            stop_loss=previous_low + previous_range * stop_loss_fraction,
            take_profit=previous_low - previous_range * take_profit_fraction,
        )
    return None


class InsideBarMomentum(Strategy):
    """Place a stop-entry bracket after each bullish or bearish inside bar.

    A new qualified pattern cancels pending orders, closes any open position,
    and replaces the setup with levels derived from the latest mother bar.
    """

    def __init__(self, config: InsideBarMomentumConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._previous_bar: Bar | None = None
        self._entry_order_id: ClientOrderId | None = None
        self._exit_order_ids: set[ClientOrderId] = set()
        self._active_setup: InsideBarSetup | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._previous_bar = data

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        previous = self._previous_bar
        self._previous_bar = bar
        if previous is None:
            return
        setup = calculate_inside_bar_setup(
            previous_open=previous.open.as_double(),
            previous_high=previous.high.as_double(),
            previous_low=previous.low.as_double(),
            previous_close=previous.close.as_double(),
            current_high=bar.high.as_double(),
            current_low=bar.low.as_double(),
            stop_entry_fraction=float(self.config.stop_entry_fraction),
            stop_loss_fraction=float(self.config.stop_loss_fraction),
            take_profit_fraction=float(self.config.take_profit_fraction),
        )
        if setup is None:
            return
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_order_id = None
        self._exit_order_ids.clear()
        self._active_setup = None
        self._submit_setup(setup)

    def _submit_setup(self, setup: InsideBarSetup) -> None:
        """Size risk from equity and submit one stop-entry bracket order list."""

        assert self.instrument is not None
        account = self.cache.account_for_venue(self.instrument.id.venue)
        if account is None:
            return
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            return
        risk_per_unit = abs(setup.entry - setup.stop_loss)
        if risk_per_unit <= 0.0 or float(self.config.risk_fraction) <= 0.0:
            return
        raw_quantity = math.floor(
            balance.as_double() * float(self.config.risk_fraction) / risk_per_unit,
        )
        if raw_quantity <= 0:
            return
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            entry_price = self.instrument.make_price(setup.entry)
            stop_loss_price = self.instrument.make_price(setup.stop_loss)
            take_profit_price = self.instrument.make_price(setup.take_profit)
        except ValueError:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.instrument.id,
            order_side=setup.side,
            quantity=quantity,
            trigger_price=entry_price,
        )
        self._entry_order_id = order.client_order_id
        self._active_setup = InsideBarSetup(
            side=setup.side,
            entry=entry_price.as_double(),
            stop_loss=stop_loss_price.as_double(),
            take_profit=take_profit_price.as_double(),
        )
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        """Attach reduce-only exits after entry, or cancel the sibling exit."""

        if event.client_order_id in self._exit_order_ids:
            self.cancel_all_orders(self.config.instrument_id)
            self._exit_order_ids.clear()
            self._active_setup = None
            return
        if event.client_order_id != self._entry_order_id or self._active_setup is None:
            return
        setup = self._active_setup
        exit_side = OrderSide.SELL if setup.side == OrderSide.BUY else OrderSide.BUY
        take_profit = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.last_qty,
            price=self.instrument.make_price(setup.take_profit),
            reduce_only=True,
        )
        stop_loss = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.last_qty,
            trigger_price=self.instrument.make_price(setup.stop_loss),
            reduce_only=True,
        )
        self._entry_order_id = None
        self._exit_order_ids = {take_profit.client_order_id, stop_loss.client_order_id}
        self.submit_order(take_profit)
        self.submit_order(stop_loss)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
