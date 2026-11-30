from __future__ import annotations

from dataclasses import dataclass
from math import floor

from nautilus_trader.config import NonNegativeFloat
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class ValueAveragingOrder:
    """A single rebalance instruction expressed in base-asset units."""

    side: str
    price: float
    quantity: float
    quote_delta: float


def adjust_float(value: float) -> float:
    """Apply the FMZ source's three-decimal floor operation."""
    return floor(value * 1000.0) / 1000.0


def calculate_value_averaging_order(
    *,
    current_price: float,
    current_quantity: float,
    invest_count: int,
    money_every_month: float,
    invest_interval_minutes: int,
    slide_price: float,
) -> ValueAveragingOrder | None:
    """Return the next FMZ-compatible rebalance order, or ``None``.

    The source targets a linearly increasing quote value. A positive gap buys
    base units and a negative gap sells them, so rallies can reduce a position.
    """
    price = adjust_float(current_price)
    if price <= 0.0 or invest_count < 1:
        return None

    quote_per_investment = (
        money_every_month * invest_interval_minutes / (30.0 * 24.0 * 60.0)
    )
    current_value = adjust_float(current_quantity * price)
    quote_delta = adjust_float(quote_per_investment * invest_count - current_value)
    if quote_delta == 0.0:
        return None

    if quote_delta > 0.0:
        order_price = price + slide_price
        signed_quantity = adjust_float(quote_delta / order_price)
        side = "buy"
    else:
        order_price = price - slide_price
        if order_price <= 0.0:
            return None
        signed_quantity = adjust_float(quote_delta / order_price)
        side = "sell"

    quantity = abs(signed_quantity)
    if quantity == 0.0:
        return None
    return ValueAveragingOrder(
        side=side,
        price=order_price,
        quantity=quantity,
        quote_delta=quote_delta,
    )


class ValueAveragingDCAConfig(StrategyConfig, frozen=True):
    """Configuration preserving the numeric inputs of FMZ strategy 8602."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    money_every_month: PositiveFloat = 5000.0
    invest_interval_minutes: PositiveInt = 15
    slide_price: NonNegativeFloat = 0.05
    warmup_days: int = 0


class ValueAveragingDCAStrategy(Strategy):
    """Rebalance a long position toward a linearly rising quote-value target.

    Each source-frequency bar replaces any unfilled rebalance order. Position
    value above the target produces a reduce-only sell, while value below the
    target produces a buy. The lifecycle has no independent stop or take profit.
    """

    def __init__(self, config: ValueAveragingDCAConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        self._invest_count = 1
        self._working_order: object | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._cancel_working_order()
        current_quantity = self._current_base_quantity()
        instruction = calculate_value_averaging_order(
            current_price=bar.close.as_double(),
            current_quantity=current_quantity,
            invest_count=self._invest_count,
            money_every_month=self.config.money_every_month,
            invest_interval_minutes=self.config.invest_interval_minutes,
            slide_price=self.config.slide_price,
        )
        self._invest_count += 1
        if instruction is None:
            return

        quantity = instruction.quantity
        reduce_only = instruction.side == "sell"
        if reduce_only:
            if current_quantity <= 0.0:
                return
            quantity = min(quantity, current_quantity)
        self._submit_rebalance_order(instruction, quantity, reduce_only)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._discard_working_order(str(event.client_order_id))

    def on_order_rejected(self, event) -> None:
        self._discard_working_order(str(event.client_order_id))

    def on_order_denied(self, event) -> None:
        self._discard_working_order(str(event.client_order_id))

    def on_order_canceled(self, event) -> None:
        self._discard_working_order(str(event.client_order_id))

    def on_order_expired(self, event) -> None:
        self._discard_working_order(str(event.client_order_id))

    def _current_base_quantity(self) -> float:
        """Return the strategy's signed position in base-asset units."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        position = positions[0]
        quantity = position.quantity.as_double() * float(self.instrument.multiplier)
        return quantity if position.is_long else -quantity

    def _submit_rebalance_order(
        self,
        instruction: ValueAveragingOrder,
        base_quantity: float,
        reduce_only: bool,
    ) -> None:
        """Submit one crossing limit order using the source's fixed slippage."""
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            quantity = self.instrument.make_qty(base_quantity / multiplier, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {base_quantity}")
            return

        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if instruction.side == "buy" else OrderSide.SELL,
            quantity=quantity,
            price=self.instrument.make_price(instruction.price),
            time_in_force=TimeInForce.GTC,
            reduce_only=reduce_only,
        )
        self._working_order = order
        try:
            self.submit_order(order)
        except Exception:
            self._working_order = None
            raise

    def _cancel_working_order(self) -> None:
        if self._working_order is None:
            return
        self.cancel_order(self._working_order)
        self._working_order = None

    def _discard_working_order(self, order_id: str) -> None:
        if self._working_order is None:
            return
        if order_id == str(self._working_order.client_order_id):
            self._working_order = None

    def on_stop(self) -> None:
        self._cancel_working_order()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._invest_count = 1
        self._working_order = None
