from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Sequence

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
class RangeLevels:
    """Price levels derived from one completed dormant-range bar."""

    long_entry: float
    long_stop: float
    long_target: float
    short_entry: float
    short_stop: float
    short_target: float


def dormant_range_levels(
    highs: Sequence[float],
    lows: Sequence[float],
    nr_length: int,
    stop_loss_factor: float,
) -> RangeLevels | None:
    """Return FMZ-compatible levels for the latest bar, or ``None``.

    The source tests the range against ``nr_length`` bars ago but always uses
    four bars ago for entries and exits. The fixed reference offset is retained
    deliberately because changing it would alter the original signal contract.
    """
    if nr_length < 2:
        raise ValueError("nr_length must be at least 2")
    if stop_loss_factor <= 0:
        raise ValueError("stop_loss_factor must be positive")

    required = max(nr_length, 4) + 1
    if len(highs) < required or len(lows) < required:
        return None
    if lows[-1] <= lows[-1 - nr_length] or highs[-1] >= highs[-1 - nr_length]:
        return None

    reference_high = float(highs[-5])
    reference_low = float(lows[-5])
    reference_range = reference_high - reference_low
    if reference_range <= 0:
        return None
    return RangeLevels(
        long_entry=reference_high,
        long_stop=reference_high - reference_range * stop_loss_factor,
        long_target=reference_high + reference_range,
        short_entry=reference_low,
        short_stop=reference_low + reference_range * stop_loss_factor,
        short_target=reference_low - reference_range,
    )


def adjust_fixed_ratio_cash(
    equity: float,
    capital_reference: float,
    cash_order: float,
    fixed_ratio: float,
    increasing_order_amount: float,
) -> tuple[float, float]:
    """Return ``(capital_reference, cash_order)`` after crossed equity bands."""
    if fixed_ratio <= 0 or increasing_order_amount <= 0:
        raise ValueError("fixed-ratio inputs must be positive")
    if equity > capital_reference + fixed_ratio:
        levels = int((equity - capital_reference) / fixed_ratio)
        return (
            capital_reference + levels * fixed_ratio,
            cash_order + levels * increasing_order_amount,
        )
    if equity < capital_reference - fixed_ratio:
        levels = int((capital_reference - equity) / fixed_ratio)
        return (
            capital_reference - levels * fixed_ratio,
            cash_order - levels * increasing_order_amount,
        )
    return capital_reference, cash_order


class DormantRangeReversalConfig(StrategyConfig, frozen=True):
    """Configuration for the daily dormant-range breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    nr_length: PositiveInt = 4
    stop_loss_factor: PositiveFloat = 0.5
    fixed_ratio: PositiveFloat = 400.0
    increasing_order_amount: PositiveFloat = 200.0
    cash_fraction: PositiveFloat = 0.95
    warmup_days: PositiveInt = 5


class DormantRangeReversal(Strategy):
    """Place opposing stop entries around a completed dormant range."""

    def __init__(self, config: DormantRangeReversalConfig) -> None:
        super().__init__(config)
        if config.nr_length < 2:
            raise ValueError("nr_length must be at least 2")
        if config.cash_fraction > 1:
            raise ValueError("cash_fraction must not exceed 1")
        minimum_warmup = max(config.nr_length, 4) + 1
        if config.warmup_days < minimum_warmup:
            raise ValueError(f"warmup_days must be at least {minimum_warmup}")

        self.instrument: Instrument | None = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._levels: RangeLevels | None = None
        self._entry_orders: dict[OrderSide, object] = {}
        self._exit_orders: list[object] = []
        self._entry_quantity = None
        self._capital_reference: float | None = None
        self._cash_order: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._append_bar(bar)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._cancel_entry(OrderSide.SELL)
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self._cancel_entry(OrderSide.BUY)
            return
        if self._entry_orders or self._exit_orders:
            return

        levels = dormant_range_levels(
            self._highs,
            self._lows,
            int(self.config.nr_length),
            float(self.config.stop_loss_factor),
        )
        if levels is None:
            return
        self._submit_entry_pair(levels)

    def on_order_filled(self, event) -> None:
        """Cancel the sibling entry and attach reduce-only exits after a fill."""
        for side, order in tuple(self._entry_orders.items()):
            if event.client_order_id != order.client_order_id:
                continue
            sibling = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
            self._cancel_entry(sibling)
            self._entry_orders.pop(side, None)
            self._submit_exits(side)
            return

        for order in tuple(self._exit_orders):
            if event.client_order_id == order.client_order_id:
                self._cancel_working_orders()
                self._levels = None
                self._entry_quantity = None
                return

    def _append_bar(self, bar: Bar) -> None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        retained = max(int(self.config.nr_length), 4) + 1
        del self._highs[:-retained]
        del self._lows[:-retained]

    def _submit_entry_pair(self, levels: RangeLevels) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(levels.long_entry)
        if quantity is None:
            return
        buy = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            trigger_price=self.instrument.make_price(levels.long_entry),
        )
        sell = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=self.instrument.make_price(levels.short_entry),
        )
        self._levels = levels
        self._entry_quantity = quantity
        self._entry_orders = {OrderSide.BUY: buy, OrderSide.SELL: sell}
        self.submit_order(buy)
        self.submit_order(sell)

    def _submit_exits(self, entry_side: OrderSide) -> None:
        assert self.instrument is not None
        assert self._levels is not None
        assert self._entry_quantity is not None
        if entry_side == OrderSide.BUY:
            exit_side = OrderSide.SELL
            stop_price = self._levels.long_stop
            target_price = self._levels.long_target
        else:
            exit_side = OrderSide.BUY
            stop_price = self._levels.short_stop
            target_price = self._levels.short_target

        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=self._entry_quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        target = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=self._entry_quantity,
            price=self.instrument.make_price(target_price),
            reduce_only=True,
        )
        self._exit_orders = [stop, target]
        self.submit_order(stop)
        self.submit_order(target)

    def _position_quantity(self, reference_price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None

        equity = balance.as_double()
        if self._capital_reference is None:
            self._capital_reference = equity
            self._cash_order = equity * float(self.config.cash_fraction)
        assert self._cash_order is not None
        self._capital_reference, self._cash_order = adjust_fixed_ratio_cash(
            equity,
            self._capital_reference,
            self._cash_order,
            float(self.config.fixed_ratio),
            float(self.config.increasing_order_amount),
        )
        multiplier = float(self.instrument.multiplier)
        raw_quantity = self._cash_order / (reference_price * multiplier)
        if raw_quantity <= 0:
            self.log.warning("Fixed-ratio cash allocation is not positive")
            return None
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def _cancel_entry(self, side: OrderSide) -> None:
        order = self._entry_orders.pop(side, None)
        if order is not None:
            self.cancel_order(order)

    def _cancel_working_orders(self) -> None:
        for order in tuple(self._entry_orders.values()) + tuple(self._exit_orders):
            self.cancel_order(order)
        self._entry_orders.clear()
        self._exit_orders.clear()

    def on_stop(self) -> None:
        self._cancel_working_orders()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._levels = None
        self._entry_orders.clear()
        self._exit_orders.clear()
        self._entry_quantity = None
        self._capital_reference = None
        self._cash_order = None
