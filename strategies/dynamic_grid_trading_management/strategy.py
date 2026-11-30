"""Dynamic grid management strategy migrated from FMZ PineScript 434185."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class GridAction:
    """A source-sized position change and its crossed grid level."""

    side: OrderSide
    quantity: float
    level: float


class PriorPeriodPivot:
    """Return the prior confirmed calendar-period HLC3 pivot."""

    def __init__(self, period: str) -> None:
        if period not in {"day", "week", "15d", "month"}:
            raise ValueError("pivot_period is invalid")
        self.period = period
        self.bucket: tuple[int, ...] | None = None
        self.high = 0.0
        self.low = 0.0
        self.close = 0.0
        self.confirmed: float | None = None

    def _bucket(self, timestamp_ns: int) -> tuple[int, ...]:
        moment = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=timezone.utc)
        if self.period == "day":
            return moment.year, moment.month, moment.day
        if self.period == "week":
            iso_year, iso_week, _ = moment.isocalendar()
            return iso_year, iso_week
        if self.period == "15d":
            return moment.year, moment.month, 1 if moment.day <= 15 else 2
        return moment.year, moment.month

    def update(self, timestamp_ns: int, high: float, low: float, close: float) -> float | None:
        """Update period prices and return the pivot known before this bar."""
        bucket = self._bucket(timestamp_ns)
        if self.bucket is None:
            self.bucket = bucket
            self.high = high
            self.low = low
            self.close = close
        elif bucket != self.bucket:
            self.confirmed = (self.high + self.low + self.close) / 3.0
            self.bucket = bucket
            self.high = high
            self.low = low
            self.close = close
        else:
            self.high = max(self.high, high)
            self.low = min(self.low, low)
            self.close = close
        return self.confirmed


class DynamicGridState:
    """Track PineScript series state for the long-only grid lifecycle."""

    MAX_LEVELS = 15

    def __init__(self, *, width: float, buy_cash: float, sell_contracts: float) -> None:
        if width <= 0.0:
            raise ValueError("width must be positive")
        if buy_cash <= 0.0 or sell_contracts <= 0.0:
            raise ValueError("trade quantities must be positive")
        self.width = width
        self.buy_cash = buy_cash
        self.sell_contracts = sell_contracts
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.open_price: float | None = None
        self.final_buy_price: float | None = None
        self.final_sell_price: float | None = None
        self.final_open_price: float | None = None
        self.average_price: float | None = None
        self.position_size = 0.0
        self.sum_buy = 0.0
        self.sum_buy_quantity = 0.0
        self.buy_count = 0
        self.sell_count = 0

    def _down_origin(self, pivot: float) -> float:
        if self.final_sell_price is not None and self.final_sell_price <= pivot:
            return (self.final_sell_price // self.width) * self.width - self.width
        return (pivot // self.width) * self.width

    def _up_origin(self) -> float | None:
        if self.average_price is None:
            return None
        rounded = -(-self.average_price // self.width) * self.width
        return rounded + self.width

    def _crossed_down(self, low: float, high: float, level: float) -> bool:
        return self.previous_low is not None and self.previous_low >= level and low < level and high >= level

    def _crossed_up(self, low: float, high: float, level: float) -> bool:
        return self.previous_high is not None and self.previous_high <= level and high > level and low <= level

    def process_bar(self, *, high: float, low: float, close: float, pivot: float) -> list[GridAction]:
        """Return grid actions in the source loop order for one completed bar."""
        if min(high, low, close, pivot) <= 0.0:
            raise ValueError("bar and pivot prices must be positive")
        down_origin = self._down_origin(pivot)
        up_origin = self._up_origin()
        prior_reference = self.open_price if self.buy_count == 0 else self.final_open_price
        buy_levels: set[float] = set()
        sell_levels: set[float] = set()
        open_candidate = self.open_price
        final_buy = self.final_buy_price
        final_sell = self.final_sell_price
        final_open = self.final_open_price

        for index in range(1, self.MAX_LEVELS + 1):
            down_level = down_origin - self.width * (index - 1)
            if self._crossed_down(low, high, down_level):
                open_candidate = down_level
                if prior_reference is not None and down_level < prior_reference - self.width / 4.0:
                    buy_levels.add(down_level)
                    final_buy = down_level
                    final_open = down_level
            if up_origin is not None:
                up_level = up_origin + self.width * (index - 1)
                if self._crossed_up(low, high, up_level):
                    open_candidate = up_level
                    reference = self.open_price if self.sell_count == 0 else self.final_open_price
                    if reference is not None and up_level > reference + self.width / 4.0:
                        sell_levels.add(up_level)
                        final_sell = up_level
                        final_open = up_level

        actions: list[GridAction] = []
        for index in range(1, self.MAX_LEVELS + 1):
            down_level = down_origin - self.width * (index - 1)
            if down_level in buy_levels:
                quantity = self.buy_cash / close
                self.buy_count += 1
                self.sell_count = 0
                self.sum_buy += (final_open or down_level) * quantity
                self.sum_buy_quantity += quantity
                self.average_price = self.sum_buy / self.sum_buy_quantity
                self.position_size += quantity
                actions.append(GridAction(OrderSide.BUY, quantity, down_level))
            if up_origin is not None:
                up_level = up_origin + self.width * (index - 1)
                if up_level in sell_levels and self.position_size > 0.0:
                    quantity = min(self.sell_contracts, self.position_size)
                    self.buy_count = 0
                    self.sell_count += 1
                    self.sum_buy = 0.0
                    self.sum_buy_quantity = 0.0
                    self.position_size -= quantity
                    actions.append(GridAction(OrderSide.SELL, quantity, up_level))

        self.open_price = open_candidate
        self.final_buy_price = final_buy
        self.final_sell_price = final_sell
        self.final_open_price = final_open
        self.previous_high = high
        self.previous_low = low
        return actions


class DynamicGridTradingManagementConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    width: PositiveFloat = 500.0
    buy_cash: PositiveFloat = 10000.0
    sell_contracts: PositiveFloat = 2.0
    pivot_period: str = "month"
    warmup_days: PositiveInt = 62


class DynamicGridTradingManagement(Strategy):
    """Submit long entries and partial reductions at crossed grid levels."""

    def __init__(self, config: DynamicGridTradingManagementConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._pivot = PriorPeriodPivot(str(config.pivot_period))
        self._state = DynamicGridState(
            width=float(config.width),
            buy_cash=float(config.buy_cash),
            sell_contracts=float(config.sell_contracts),
        )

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
            self._pivot.update(
                int(data.ts_event),
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        pivot = self._pivot.update(
            int(bar.ts_event),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if pivot is None:
            return
        actions = self._state.process_bar(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            pivot=pivot,
        )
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
        self._pivot = PriorPeriodPivot(str(self.config.pivot_period))
        self._state = DynamicGridState(
            width=float(self.config.width),
            buy_cash=float(self.config.buy_cash),
            sell_contracts=float(self.config.sell_contracts),
        )
