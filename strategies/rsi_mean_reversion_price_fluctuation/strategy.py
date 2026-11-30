from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_above(previous: float, current: float, level: float) -> bool:
    """Return Pine-compatible crossover semantics for a fixed level."""
    return previous <= level and current > level


def long_entry_signal(
    *,
    previous_rsi: float,
    rsi: float,
    oversold: float,
    close: float,
    moving_average: float,
) -> bool:
    """Return the source long signal without adding trend or risk filters."""
    return crossed_above(previous_rsi, rsi, oversold) and close < moving_average


def averaging_levels(signal_close: float, drops: tuple[float, ...]) -> tuple[float, ...]:
    """Return the first entry and five source averaging prices in order."""
    return (signal_close,) + tuple(signal_close * (1.0 - drop / 100.0) for drop in drops)


def source_exit_price(
    *,
    layer_price: float,
    close: float,
    average_price: float,
    profit_percent: float,
) -> float:
    """Return the dynamic per-entry limit price used by the Pine source."""
    target = average_price * (1.0 + profit_percent / 100.0)
    if close < target:
        return layer_price + close * profit_percent / 100.0
    return target


class RsiMeanReversionPriceFluctuationConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults from FMZ 427920."""

    instrument_id: InstrumentId
    bar_type: BarType
    portfolio_percent: PositiveFloat = 15.0
    second_entry_drop_percent: PositiveFloat = 2.0
    third_entry_drop_percent: PositiveFloat = 3.0
    fourth_entry_drop_percent: PositiveFloat = 5.0
    fifth_entry_drop_percent: PositiveFloat = 10.0
    sixth_entry_drop_percent: PositiveFloat = 16.0
    moving_average_period: PositiveInt = 100
    rsi_period: PositiveInt = 14
    oversold: float = 30.0
    overbought: float = 70.0
    take_profit_percent: PositiveFloat = 5.0
    weekly_dca_enabled: bool = False
    weekly_dca_quote_amount: PositiveFloat = 40.0
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1


class RsiMeanReversionPriceFluctuationStrategy(Strategy):
    """Long-only RSI averaging strategy with optional weekly DCA entries."""

    def __init__(self, config: RsiMeanReversionPriceFluctuationConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self._closes: list[float] = []
        self._previous_rsi: float | None = None
        self._levels: tuple[float, ...] = ()
        self._entry_orders: dict[str, object] = {}
        self._entry_labels: dict[str, str] = {}
        self._exit_orders: dict[str, object] = {}
        self._exit_labels: dict[str, str] = {}
        self._lot_quantities: dict[str, float] = {}
        self._last_week: tuple[int, int] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        self.rsi.update_raw(close)
        self._closes.append(close)
        if len(self._closes) > self.config.moving_average_period:
            self._closes.pop(0)

        week = self._week_key(bar.ts_event)
        new_week = self._last_week is not None and week != self._last_week
        self._last_week = week

        current_rsi = self.rsi.value * 100.0 if self.rsi.initialized else None
        moving_average = (
            sum(self._closes) / self.config.moving_average_period
            if len(self._closes) == self.config.moving_average_period
            else None
        )

        if allow_orders and self._levels and not self.portfolio.is_net_long(self.config.instrument_id):
            self._reset_position_cycle()

        if (
            allow_orders
            and not self._levels
            and current_rsi is not None
            and self._previous_rsi is not None
            and moving_average is not None
            and long_entry_signal(
                previous_rsi=self._previous_rsi,
                rsi=current_rsi,
                oversold=self.config.oversold,
                close=close,
                moving_average=moving_average,
            )
        ):
            self._levels = averaging_levels(close, self._drop_percentages())
            self._submit_market_entry("Long1", self._portfolio_quantity(open_price))

        if allow_orders and self._levels and self.portfolio.is_net_long(self.config.instrument_id):
            self._replace_next_layer_order(open_price)
            if self.config.weekly_dca_enabled and new_week:
                average_price = self._position_average_price()
                if average_price is not None and close < average_price:
                    self._submit_market_entry(
                        "DCA",
                        self.config.weekly_dca_quote_amount / open_price,
                    )
            self._replace_exit_orders(close)

        self._previous_rsi = current_rsi

    def _drop_percentages(self) -> tuple[float, ...]:
        """Return the five configurable source layer offsets."""
        return (
            self.config.second_entry_drop_percent,
            self.config.third_entry_drop_percent,
            self.config.fourth_entry_drop_percent,
            self.config.fifth_entry_drop_percent,
            self.config.sixth_entry_drop_percent,
        )

    @staticmethod
    def _week_key(ts_event: int) -> tuple[int, int]:
        """Return the UTC ISO year and week used by Pine's weekly boundary."""
        instant = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        iso = instant.isocalendar()
        return iso.year, iso.week

    def _portfolio_quantity(self, open_price: float) -> float:
        """Convert the source percent-of-equity size into base quantity."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            return 0.0
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            return 0.0
        quote_amount = balance.as_double() * self.config.portfolio_percent / 100.0
        return quote_amount / open_price

    def _make_quantity(self, raw_quantity: float):
        """Return an instrument-valid quantity or None for an unusable size."""
        assert self.instrument is not None
        if raw_quantity <= 0.0:
            self.log.warning("Entry quantity is not positive")
            return None
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning("Quantity violates instrument precision")
            return None

    def _submit_market_entry(self, label: str, raw_quantity: float) -> None:
        """Submit a source market entry and retain its logical entry label."""
        quantity = self._make_quantity(raw_quantity)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        client_id = str(order.client_order_id)
        self._entry_orders[client_id] = order
        self._entry_labels[client_id] = label
        self.submit_order(order)

    def _replace_next_layer_order(self, open_price: float) -> None:
        """Keep only the next sequential Pine averaging limit active."""
        filled = sum(1 for label in self._lot_quantities if label.startswith("Long"))
        if filled <= 0 or filled >= 6:
            return
        label = f"Long{filled + 1}"
        for client_id, existing_label in tuple(self._entry_labels.items()):
            if existing_label == label:
                order = self._entry_orders.pop(client_id, None)
                self._entry_labels.pop(client_id, None)
                if order is not None:
                    self.cancel_order(order)
        quantity = self._make_quantity(self._portfolio_quantity(open_price))
        if quantity is None:
            return
        assert self.instrument is not None
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=self.instrument.make_price(self._levels[filled]),
        )
        client_id = str(order.client_order_id)
        self._entry_orders[client_id] = order
        self._entry_labels[client_id] = label
        self.submit_order(order)

    def _position_average_price(self) -> float | None:
        """Return the quantity-weighted average for this strategy's open positions."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if total_quantity <= 0.0:
            return None
        return sum(
            position.avg_px_open * position.quantity.as_double() for position in positions
        ) / total_quantity

    def _replace_exit_orders(self, close: float) -> None:
        """Replace per-entry exits using the source's bar-close limit formulas."""
        average_price = self._position_average_price()
        if average_price is None:
            return
        for order in tuple(self._exit_orders.values()):
            self.cancel_order(order)
        self._exit_orders.clear()
        self._exit_labels.clear()

        assert self.instrument is not None
        for label, raw_quantity in tuple(self._lot_quantities.items()):
            quantity = self._make_quantity(raw_quantity)
            if quantity is None:
                continue
            if label == "DCA":
                exit_price = average_price * (1.0 + self.config.take_profit_percent / 100.0)
            else:
                layer_index = int(label.removeprefix("Long")) - 1
                exit_price = source_exit_price(
                    layer_price=self._levels[layer_index],
                    close=close,
                    average_price=average_price,
                    profit_percent=self.config.take_profit_percent,
                )
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                price=self.instrument.make_price(exit_price),
                reduce_only=True,
            )
            client_id = str(order.client_order_id)
            self._exit_orders[client_id] = order
            self._exit_labels[client_id] = label
            self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Update logical Pine lots from entry and exit fill events."""
        client_id = str(event.client_order_id)
        fill_quantity = event.last_qty.as_double()
        entry_label = self._entry_labels.get(client_id)
        if entry_label is not None:
            self._lot_quantities[entry_label] = self._lot_quantities.get(entry_label, 0.0) + fill_quantity
            return
        exit_label = self._exit_labels.get(client_id)
        if exit_label is None:
            return
        remaining = self._lot_quantities.get(exit_label, 0.0) - fill_quantity
        if remaining > 0.0:
            self._lot_quantities[exit_label] = remaining
        else:
            self._lot_quantities.pop(exit_label, None)

    def _reset_position_cycle(self) -> None:
        """Cancel stale source orders after all open entries have exited."""
        for order in tuple(self._entry_orders.values()) + tuple(self._exit_orders.values()):
            self.cancel_order(order)
        self._levels = ()
        self._entry_orders.clear()
        self._entry_labels.clear()
        self._exit_orders.clear()
        self._exit_labels.clear()
        self._lot_quantities.clear()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._closes.clear()
        self._previous_rsi = None
        self._levels = ()
        self._entry_orders.clear()
        self._entry_labels.clear()
        self._exit_orders.clear()
        self._exit_labels.clear()
        self._lot_quantities.clear()
        self._last_week = None
