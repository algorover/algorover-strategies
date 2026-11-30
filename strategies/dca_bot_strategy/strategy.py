from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SIGNAL_INTERVAL_NS = 15 * 60 * 60 * 1_000_000_000


@dataclass(frozen=True)
class SafetyOrderLevel:
    """One safety order represented by its limit price and quote notional."""

    price: float
    quote_notional: float


def calculate_safety_order_levels(
    *,
    anchor_price: float,
    price_deviation_pct: float,
    safety_order_quote: float,
    volume_scale: float,
    step_scale: float,
    max_safety_orders: int,
) -> list[SafetyOrderLevel]:
    """Return safety orders in the same recursive sequence as the FMZ source."""
    latest_price = anchor_price
    levels: list[SafetyOrderLevel] = []
    for index in range(max_safety_orders):
        deviation = price_deviation_pct / 100.0 * step_scale**index
        latest_price *= 1.0 - deviation
        levels.append(
            SafetyOrderLevel(
                price=latest_price,
                quote_notional=safety_order_quote * volume_scale**index,
            ),
        )
    return levels


def update_trailing_take_profit(
    *,
    average_entry_price: float,
    take_profit_pct: float,
    trailing_take_profit_pct: float,
    close: float,
    high: float,
    active: bool,
    maximum: float,
) -> tuple[bool, float, float | None]:
    """Update FMZ trailing state and return ``(active, maximum, stop_price)``.

    The maximum advances only on bars whose close remains at or above the
    take-profit activation threshold, matching the original PineScript flow.
    """
    activation_price = average_entry_price * (1.0 + take_profit_pct / 100.0)
    if close >= activation_price:
        maximum = max(high, maximum)
        active = True
    if not active:
        return False, maximum, None
    stop_price = maximum * (1.0 - trailing_take_profit_pct / 100.0)
    return True, maximum, stop_price


class DCABotStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the numeric inputs of FMZ strategy 427900."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    price_deviation_pct: NonNegativeFloat = 1.0
    take_profit_pct: NonNegativeFloat = 1.0
    trailing_take_profit_pct: NonNegativeFloat = 0.5
    base_order_quote: PositiveFloat = 10.0
    safety_order_quote: PositiveFloat = 20.0
    safety_order_volume_scale: PositiveFloat = 2.0
    safety_order_step_scale: PositiveFloat = 1.5
    max_safety_orders: PositiveInt = 5
    warmup_days: PositiveInt = 1


class DCABotStrategy(Strategy):
    """Long-only DCA strategy with fixed or trailing take-profit exits.

    A new cycle submits the base limit order and every recursively spaced
    safety limit order from the same bar-open anchor. Exit prices use the
    actual average entry price, so filled safety orders lower the target.
    """

    def __init__(self, config: DCABotStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        self._aggregate_open: float | None = None
        self._aggregate_high = 0.0
        self._aggregate_close = 0.0
        self._entry_orders: dict[str, object] = {}
        self._exit_order: object | None = None
        self._exit_signature: tuple[str, float, float] | None = None
        self._cycle_started = False
        self._trailing_active = False
        self._trailing_max = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal_values = self._aggregate_source_bar(bar)
        if signal_values is None:
            return
        signal_open, signal_high, signal_close = signal_values

        position = self._open_position()
        if position is None:
            if self._cycle_started and not self._has_open_entry_orders():
                self._reset_cycle()
            if not self._cycle_started and signal_close > 0.0:
                self._submit_cycle(signal_open)
            return

        average_entry_price = float(position.avg_px_open)
        quantity = position.quantity
        if self.config.trailing_take_profit_pct <= 0.0:
            target = average_entry_price * (1.0 + self.config.take_profit_pct / 100.0)
            self._replace_exit_order("limit", target, quantity)
            return

        self._trailing_active, self._trailing_max, stop_price = update_trailing_take_profit(
            average_entry_price=average_entry_price,
            take_profit_pct=self.config.take_profit_pct,
            trailing_take_profit_pct=self.config.trailing_take_profit_pct,
            close=signal_close,
            high=signal_high,
            active=self._trailing_active,
            maximum=self._trailing_max,
        )
        if stop_price is not None:
            self._replace_exit_order("stop", stop_price, quantity)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order_id = str(event.client_order_id)
        if event.order_side == OrderSide.BUY:
            return
        if self._exit_order is not None and order_id == str(self._exit_order.client_order_id):
            if self._open_position() is None:
                self.cancel_all_orders(self.config.instrument_id)
                self._reset_cycle()

    def on_order_rejected(self, event) -> None:
        self._discard_order(str(event.client_order_id))

    def on_order_denied(self, event) -> None:
        self._discard_order(str(event.client_order_id))

    def on_order_canceled(self, event) -> None:
        self._discard_order(str(event.client_order_id))

    def on_order_expired(self, event) -> None:
        self._discard_order(str(event.client_order_id))

    def _submit_cycle(self, anchor_price: float) -> None:
        """Submit the base order and all safety orders from one shared anchor."""
        self._cycle_started = True
        self._submit_entry_limit(anchor_price, self.config.base_order_quote)
        for level in calculate_safety_order_levels(
            anchor_price=anchor_price,
            price_deviation_pct=self.config.price_deviation_pct,
            safety_order_quote=self.config.safety_order_quote,
            volume_scale=self.config.safety_order_volume_scale,
            step_scale=self.config.safety_order_step_scale,
            max_safety_orders=self.config.max_safety_orders,
        ):
            self._submit_entry_limit(level.price, level.quote_notional)

    def _aggregate_source_bar(self, bar: Bar) -> tuple[float, float, float] | None:
        """Build epoch-aligned 15-hour bars from the FMZ 15-minute base bars.

        A completed aggregate returns ``(open, high, close)``. The absolute
        epoch boundary prevents a backtest window from shifting bar alignment.
        """
        bar_open = bar.open.as_double()
        bar_high = bar.high.as_double()
        bar_close = bar.close.as_double()
        if self._aggregate_open is None:
            self._aggregate_open = bar_open
            self._aggregate_high = bar_high
        else:
            self._aggregate_high = max(self._aggregate_high, bar_high)
        self._aggregate_close = bar_close

        if bar.ts_event % SIGNAL_INTERVAL_NS != 0:
            return None

        completed = (
            self._aggregate_open,
            self._aggregate_high,
            self._aggregate_close,
        )
        self._aggregate_open = None
        self._aggregate_high = 0.0
        self._aggregate_close = 0.0
        return completed

    def _submit_entry_limit(self, price: float, quote_notional: float) -> None:
        assert self.instrument is not None
        quantity = self._quantity_from_quote(price, quote_notional)
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=self.instrument.make_price(price),
            time_in_force=TimeInForce.GTC,
        )
        order_id = str(order.client_order_id)
        self._entry_orders[order_id] = order
        try:
            self.submit_order(order)
        except Exception:
            self._entry_orders.pop(order_id, None)
            raise

    def _replace_exit_order(self, kind: str, price: float, quantity) -> None:
        assert self.instrument is not None
        rounded_price = self.instrument.make_price(price)
        signature = (kind, rounded_price.as_double(), quantity.as_double())
        if signature == self._exit_signature:
            return
        if self._exit_order is not None:
            self.cancel_order(self._exit_order)

        if kind == "limit":
            order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                price=rounded_price,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
        else:
            order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                trigger_price=rounded_price,
                trigger_type=TriggerType.LAST_PRICE,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            )
        self._exit_order = order
        self._exit_signature = signature
        try:
            self.submit_order(order)
        except Exception:
            self._exit_order = None
            self._exit_signature = None
            raise

    def _quantity_from_quote(self, price: float, quote_notional: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        raw_quantity = quote_notional / (price * multiplier)
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_open_entry_orders(self) -> bool:
        open_ids = {
            str(order.client_order_id)
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        }
        return any(order_id in open_ids for order_id in self._entry_orders)

    def _discard_order(self, order_id: str) -> None:
        self._entry_orders.pop(order_id, None)
        if self._exit_order is not None and order_id == str(self._exit_order.client_order_id):
            self._exit_order = None
            self._exit_signature = None

    def _reset_cycle(self) -> None:
        self._entry_orders.clear()
        self._exit_order = None
        self._exit_signature = None
        self._cycle_started = False
        self._trailing_active = False
        self._trailing_max = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self._reset_cycle()

    def on_reset(self) -> None:
        self._reset_cycle()
        self._aggregate_open = None
        self._aggregate_high = 0.0
        self._aggregate_close = 0.0
