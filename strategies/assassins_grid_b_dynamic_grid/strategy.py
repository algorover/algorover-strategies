"""Long-only dynamic grid strategy migrated from FMZ PineScript 442202."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class GridAction:
    """A base-quantity position change at a source-derived grid price."""

    side: OrderSide
    quantity: float
    price: float


def triangular_sum(value: int) -> float:
    """Return the PineScript triangular sum used for progressive exits."""
    return (value * value + value) / 2.0


def grid_width(
    option: str,
    width_parameter: float,
    maximum_open_price: float,
    buys_below_ema: int,
) -> float:
    """Return one grid step using the three FMZ width definitions."""
    if option == "arithmetic_price":
        return width_parameter
    if option == "geometric_sell":
        return maximum_open_price * width_parameter / 100.0
    if option == "geometric_fall":
        return maximum_open_price / buys_below_ema * width_parameter / 100.0
    raise ValueError("width_type is invalid")


class AssassinsGridState:
    """Track the source grid, synthetic cash, and partial long position."""

    def __init__(
        self,
        *,
        first_price: float,
        starting_balance: float,
        width_type: str,
        width_parameter: float,
        buys_above_ema: int,
        buys_below_ema: int,
        sells_above_ema: int,
        sells_below_ema: int,
        initial_capital_pct: float,
        commission_pct: float,
    ) -> None:
        if first_price <= 0.0 or starting_balance <= 0.0:
            raise ValueError("first_price and starting_balance must be positive")
        if min(buys_above_ema, buys_below_ema, sells_above_ema, sells_below_ema) < 1:
            raise ValueError("grid trade counts must be positive")
        if width_parameter <= 0.0:
            raise ValueError("width_parameter must be positive")
        if not 0.0 < initial_capital_pct <= 100.0:
            raise ValueError("initial_capital_pct must be within (0, 100]")
        if not 0.0 <= commission_pct <= 100.0:
            raise ValueError("commission_pct must be within [0, 100]")
        self.first_price = first_price
        self.balance = starting_balance
        self.width_type = width_type
        self.width_parameter = width_parameter
        self.buys_above_ema = buys_above_ema
        self.buys_below_ema = buys_below_ema
        self.sells_above_ema = sells_above_ema
        self.sells_below_ema = sells_below_ema
        self.initial_capital_pct = initial_capital_pct
        self.commission_rate = commission_pct / 100.0
        self.position_cash = 0.0
        self.position_size = 0.0
        self.average_price = 0.0
        self.final_buy_price: float | None = None
        self.final_sell_price: float | None = None
        self.final_open_price: float | None = None
        self.buy_limit_price: float | None = None
        self.sell_limit_price: float | None = None
        self.maximum_open_price = first_price
        self.buy_count = 0
        self.sell_count = 0
        self.ema_snapshot: float | None = None

    def _width(self) -> float:
        return grid_width(
            self.width_type,
            self.width_parameter,
            self.maximum_open_price,
            self.buys_below_ema,
        )

    def _buy_capacity(self) -> int:
        if self.buy_limit_price is not None and self.ema_snapshot is not None:
            if self.buy_limit_price >= self.ema_snapshot:
                return self.buys_above_ema
        return self.buys_below_ema

    def _sell_capacity(self) -> int:
        if self.sell_limit_price is not None and self.ema_snapshot is not None:
            if self.sell_limit_price < self.ema_snapshot:
                return self.sells_below_ema
        return self.sells_above_ema

    def _cash(self) -> float:
        return max(0.0, self.balance - self.position_cash)

    def _down_level(self, pivot: float) -> float:
        width = self._width()
        if self.final_open_price is None:
            return self.first_price
        if self.final_sell_price is not None and self.final_sell_price <= pivot:
            if self.position_size > 0.0:
                if self.final_buy_price is None:
                    if self.width_type == "arithmetic_price":
                        return (self.final_sell_price // width) * width - width
                    return self.final_sell_price - width
                return self.final_buy_price - width
            if self.width_type == "arithmetic_price":
                return (pivot // width) * width - width
            return pivot
        if self.final_buy_price is None:
            if self.width_type == "arithmetic_price":
                return (pivot // width) * width - width
            if self.final_sell_price is None:
                return pivot
            return min(pivot, self.final_sell_price - width)
        return self.final_buy_price - width

    def _up_level(self) -> float | None:
        width = self._width()
        if self.final_sell_price is not None:
            return self.final_sell_price + width
        if self.final_buy_price is None or self.position_size <= 0.0:
            return None
        level = max(self.average_price, self.final_buy_price + width)
        if self.width_type == "arithmetic_price":
            return -(-level // width) * width
        return level

    def process_bar(
        self,
        *,
        open_price: float,
        high_price: float,
        low_price: float,
        pivot: float,
        ema: float | None,
    ) -> list[GridAction]:
        """Return all same-bar grid actions in the FMZ loop execution order."""
        if min(open_price, high_price, low_price, pivot) <= 0.0:
            raise ValueError("bar and pivot prices must be positive")
        actions: list[GridAction] = []
        iterations = max(self._buy_capacity(), self._sell_capacity())
        bought_this_bar = False
        for _ in range(iterations):
            buy_capacity = self._buy_capacity()
            sell_capacity = self._sell_capacity()
            down_level = self._down_level(pivot)
            up_level = self._up_level()
            can_buy = (low_price <= down_level or open_price <= down_level) and self.buy_count < buy_capacity
            can_sell = (
                up_level is not None
                and (high_price >= up_level or open_price >= up_level)
                and self.sell_count < sell_capacity
                and not bought_this_bar
            )
            if can_buy:
                execution_price = min(open_price, down_level)
                cash = self._cash()
                if self.final_open_price is None:
                    quote_amount = cash * self.initial_capital_pct / 100.0
                else:
                    quote_amount = cash / (buy_capacity - self.buy_count)
                base_amount = quote_amount / execution_price
                if base_amount <= 0.0:
                    break
                self.final_buy_price = execution_price
                self.final_sell_price = None
                self.final_open_price = execution_price
                self.buy_count += 1
                self.sell_count = 0
                self.position_cash += execution_price * base_amount
                self.position_size += base_amount
                self.average_price = self.position_cash / self.position_size
                self.balance -= execution_price * base_amount * self.commission_rate
                self.maximum_open_price = max(self.maximum_open_price, execution_price)
                self.ema_snapshot = ema
                self.buy_limit_price = self._down_level(pivot) if self.buy_count < buy_capacity else None
                self.sell_limit_price = self._up_level()
                actions.append(GridAction(OrderSide.BUY, base_amount, execution_price))
                bought_this_bar = True
                continue
            if can_sell and up_level is not None:
                execution_price = max(open_price, up_level)
                denominator = triangular_sum(sell_capacity) - triangular_sum(self.sell_count)
                sell_amount = self.position_size * (self.sell_count + 1) / denominator
                sell_amount = min(self.position_size, sell_amount)
                self.final_buy_price = None
                self.final_sell_price = execution_price
                self.final_open_price = execution_price
                self.buy_count = 0
                self.sell_count += 1
                self.position_cash -= self.average_price * sell_amount
                self.position_size -= sell_amount
                self.balance += (execution_price - self.average_price) * sell_amount
                self.balance -= execution_price * sell_amount * self.commission_rate
                self.maximum_open_price = execution_price
                self.ema_snapshot = ema
                self.buy_limit_price = self._down_level(pivot)
                self.sell_limit_price = self._up_level() if self.sell_count < sell_capacity else None
                actions.append(GridAction(OrderSide.SELL, sell_amount, execution_price))
                continue
            break
        return actions


class FourWeekPivot:
    """Produce the prior confirmed four-week HLC3 value from daily bars."""

    PERIOD_NS = 28 * 24 * 60 * 60 * 1_000_000_000
    MONDAY_ANCHOR_NS = 4 * 24 * 60 * 60 * 1_000_000_000

    def __init__(self) -> None:
        self.bucket: int | None = None
        self.high = 0.0
        self.low = 0.0
        self.close = 0.0
        self.confirmed: float | None = None

    def update(self, bar: Bar) -> float:
        """Return the confirmed pivot available before processing this bar."""
        bucket = (int(bar.ts_event) - self.MONDAY_ANCHOR_NS) // self.PERIOD_NS
        if self.bucket is None:
            self.bucket = bucket
            self.high = bar.high.as_double()
            self.low = bar.low.as_double()
            self.close = bar.close.as_double()
        elif bucket != self.bucket:
            self.confirmed = (self.high + self.low + self.close) / 3.0
            self.bucket = bucket
            self.high = bar.high.as_double()
            self.low = bar.low.as_double()
            self.close = bar.close.as_double()
        else:
            self.high = max(self.high, bar.high.as_double())
            self.low = min(self.low, bar.low.as_double())
            self.close = bar.close.as_double()
        return self.confirmed if self.confirmed is not None else bar.open.as_double()


class ExponentialAverage:
    """Maintain the daily EMA without relying on extension indicator internals."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class AssassinsGridBDynamicGridConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    width_type: str = "geometric_fall"
    width_parameter: PositiveFloat = 75.0
    ma_length: PositiveInt = 100
    buy_quantity: PositiveFloat = 10.0
    buys_above_ema: PositiveInt = 4
    buys_below_ema: PositiveInt = 5
    last_all_in_trades: int = 2
    sell_quantity: PositiveFloat = 5.0
    sells_above_ema: PositiveInt = 20
    sells_below_ema: PositiveInt = 4
    initial_capital_pct: PositiveFloat = 10.0
    commission_pct: float = 0.1
    margin_rate_pct: PositiveFloat = 1.0
    starting_balance: PositiveFloat = 500000.0
    warmup_days: PositiveInt = 100


class AssassinsGridBDynamicGrid(Strategy):
    """Submit market adjustments for source-compatible long grid signals."""

    def __init__(self, config: AssassinsGridBDynamicGridConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._state: AssassinsGridState | None = None
        self._pivot = FourWeekPivot()
        self._ema = ExponentialAverage(int(config.ma_length))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._pivot.update(data)
            self._ema.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        pivot = self._pivot.update(bar)
        prior_ema = self._ema.value
        if self._state is None:
            self._state = AssassinsGridState(
                first_price=bar.open.as_double(),
                starting_balance=float(self.config.starting_balance),
                width_type=str(self.config.width_type),
                width_parameter=float(self.config.width_parameter),
                buys_above_ema=int(self.config.buys_above_ema),
                buys_below_ema=int(self.config.buys_below_ema),
                sells_above_ema=int(self.config.sells_above_ema),
                sells_below_ema=int(self.config.sells_below_ema),
                initial_capital_pct=float(self.config.initial_capital_pct),
                commission_pct=float(self.config.commission_pct),
            )
        actions = self._state.process_bar(
            open_price=bar.open.as_double(),
            high_price=bar.high.as_double(),
            low_price=bar.low.as_double(),
            pivot=pivot,
            ema=prior_ema,
        )
        self._ema.update(bar.close.as_double())
        for action in actions:
            self._submit_action(action)

    def _submit_action(self, action: GridAction) -> None:
        if self.instrument is None:
            return
        try:
            quantity = self.instrument.make_qty(action.quantity, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=action.side,
            quantity=quantity,
            reduce_only=action.side == OrderSide.SELL,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._state = None
        self._pivot = FourWeekPivot()
        self._ema = ExponentialAverage(int(self.config.ma_length))
