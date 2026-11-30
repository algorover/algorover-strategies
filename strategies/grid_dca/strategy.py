from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def apply_first_buy_fill(
    *,
    role: str,
    safety_orders_filled: int,
    fill_price: float,
) -> tuple[float, int, bool]:
    """Apply the first fill of a BUY order to cycle state.

    Returns ``(last_entry_price, safety_orders_filled, cycle_active)``.
    Subsequent partial fills of the same order must not call this helper.
    """
    if role == "safety":
        return fill_price, safety_orders_filled + 1, True
    if role != "initial":
        raise ValueError(f"unsupported entry role: {role}")
    return fill_price, safety_orders_filled, True


def tick_cooldown(remaining: int) -> int:
    """Decrement an active cooldown counter without going negative."""
    if remaining <= 0:
        return 0
    return remaining - 1


def capped_order_fraction(requested: float, maximum: float) -> float:
    """Bound a requested order fraction by the configured maximum."""
    if requested <= 0.0 or maximum <= 0.0:
        raise ValueError("order fractions must be positive")
    return min(requested, maximum)


class GridDCAConfig(StrategyConfig, frozen=True):
    """Exchange-agnostic price-grid DCA with full take-profit and stop-loss exits."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    initial_order_fraction: PositiveFloat = 0.35
    safety_order_fraction: PositiveFloat = 0.35
    max_order_fraction: PositiveFloat = 0.35
    price_step_pct: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    max_safety_orders: PositiveInt = 5
    cooldown_bars_after_stop_loss: PositiveInt = 3
    warmup_days: PositiveInt = 1


class GridDCA(Strategy):
    """Long-only price-grid dollar-cost averaging.

    Opens an initial market buy, then adds safety buys after each configured
    percentage drop from the last entry price. Exits the entire cycle with one
    reduce-only flatten when price reaches take-profit above the average entry
    or stop-loss below it. Venue and market selection belong in presets, not in
    this class.
    """

    def __init__(self, config: GridDCAConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.last_entry_price: float | None = None
        self.safety_orders_filled: int = 0
        self._cycle_active: bool = False
        self._pending_order_roles: dict[str, str] = {}
        self._counted_order_ids: set[str] = set()
        self._pending_stop_loss_exit: bool = False
        self._cooldown_bars_remaining: int = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            self._handle_flat_signal(close)
            return

        average_entry = self._average_entry_price()
        reference_entry = self.last_entry_price or average_entry
        if average_entry is None or reference_entry is None:
            return

        take_profit = average_entry * (1.0 + self.config.take_profit_pct / 100.0)
        stop_loss = average_entry * (1.0 - self.config.stop_loss_pct / 100.0)
        if close >= take_profit:
            self._pending_stop_loss_exit = False
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if close <= stop_loss:
            self._pending_stop_loss_exit = True
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        next_safety = reference_entry * (1.0 - self.config.price_step_pct / 100.0)
        if (
            self.safety_orders_filled < self.config.max_safety_orders
            and close <= next_safety
        ):
            self._enter(
                OrderSide.BUY,
                close,
                self.config.safety_order_fraction,
                role="safety",
            )

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if event.order_side != OrderSide.BUY:
            return
        self._handle_buy_fill(str(event.client_order_id), event.last_px.as_double())

    def _handle_buy_fill(self, order_id: str, fill_price: float) -> bool:
        """Apply a BUY fill to cycle state.

        Only known pending or already-counted order IDs are accepted. Unknown
        fills (for example late reports after ``_reset_cycle``) are ignored so
        they cannot revive ``_cycle_active``.

        Returns ``True`` when the fill updated state.
        """
        if order_id in self._counted_order_ids:
            # Later partial fills only refresh the latest reference price.
            self.last_entry_price = fill_price
            return True

        role = self._pending_order_roles.pop(order_id, None)
        if role is None:
            self.log.debug(f"Ignoring unknown BUY fill for order {order_id}")
            return False

        self.last_entry_price, self.safety_orders_filled, self._cycle_active = apply_first_buy_fill(
            role=role,
            safety_orders_filled=self.safety_orders_filled,
            fill_price=fill_price,
        )
        self._counted_order_ids.add(order_id)
        return True

    def _handle_flat_signal(self, close: float) -> None:
        """Arm SL cooldown if needed, then enter only when cooldown is clear."""
        if self._cycle_active:
            if self._pending_stop_loss_exit:
                self._cooldown_bars_remaining = self.config.cooldown_bars_after_stop_loss
            self._reset_cycle()
        if self._cooldown_bars_remaining > 0:
            self._cooldown_bars_remaining = tick_cooldown(self._cooldown_bars_remaining)
            return
        self._enter(OrderSide.BUY, close, self.config.initial_order_fraction, role="initial")

    def _clear_pending_order_role(self, client_order_id) -> None:
        order_id = str(client_order_id)
        if self._pending_order_roles.pop(order_id, None) is not None:
            self.log.debug(f"Cleared pending role for order {order_id}")

    def on_order_denied(self, event) -> None:
        self._clear_pending_order_role(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        self._clear_pending_order_role(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._clear_pending_order_role(event.client_order_id)

    def on_order_expired(self, event) -> None:
        self._clear_pending_order_role(event.client_order_id)

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, fraction: float, *, role: str) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price, fraction)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._register_and_submit(order, role)

    def _register_and_submit(self, order, role: str) -> None:
        order_id = str(order.client_order_id)
        self._pending_order_roles[order_id] = role
        try:
            self.submit_order(order)
        except Exception:
            self._pending_order_roles.pop(order_id, None)
            raise

    def _position_quantity(self, price: float, fraction: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None

        currency = self.instrument.settlement_currency
        free = account.balance_free(currency)
        total = account.balance_total(currency)
        if free is not None:
            equity = free.as_double()
        elif total is not None:
            self.log.warning(
                f"Free balance unavailable for {currency}; falling back to total balance",
            )
            equity = total.as_double()
        else:
            self.log.error(f"Balance unavailable: {currency}")
            return None

        bounded = capped_order_fraction(fraction, float(self.config.max_order_fraction))
        multiplier = float(self.instrument.multiplier)
        raw_qty = equity * bounded / (price * multiplier)
        try:
            return self.instrument.make_qty(raw_qty, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_qty}")
            return None

    def _reset_cycle(self) -> None:
        self.last_entry_price = None
        self.safety_orders_filled = 0
        self._cycle_active = False
        self._pending_order_roles.clear()
        self._counted_order_ids.clear()
        self._pending_stop_loss_exit = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        self._reset_cycle()
        self._cooldown_bars_remaining = 0

    def on_reset(self) -> None:
        self._reset_cycle()
        self._cooldown_bars_remaining = 0
