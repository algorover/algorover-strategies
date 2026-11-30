"""Bollinger middle-band direction strategy migrated from FMZ 318249."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def direction_from_closes(closes: Sequence[float], period: int) -> int:
    """Return the target side: 1 for long, -1 for short, or 0 while warming up."""
    if len(closes) < period:
        return 0
    middle = sum(closes[-period:]) / period
    if closes[-1] > middle:
        return 1
    if closes[-1] < middle:
        return -1
    return 0


class BollSimpleConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults of the FMZ source."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    stddev_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 1


class BollSimple(Strategy):
    """Hold long above the Bollinger middle band and short below it."""

    def __init__(self, config: BollSimpleConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=max(2, int(config.period)))
        self._bars_in_position = 0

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
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._closes.append(bar.close.as_double())
        if self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                price = bar.close.as_double()
                stopped = (is_long and price <= entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)) or (
                    is_short and price >= entry * (1.0 + float(self.config.stop_loss_pct) / 100.0)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    return
        else:
            self._bars_in_position = 0
        target = direction_from_closes(tuple(self._closes), int(self.config.period))
        if target == 0:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if target > 0 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_entry(OrderSide.BUY)
        elif target < 0 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_entry(OrderSide.SELL)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy has open or in-flight orders."""
        open_orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        inflight_orders = self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return bool(open_orders or inflight_orders)

    def _submit_entry(self, side: OrderSide) -> None:
        """Submit a managed, venue-rounded market order."""
        if self.instrument is None:
            return
        quantity = self._quantity(self._closes[-1])
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._bars_in_position = 0

    def _quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity,
                current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="boll-simple", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="boll-simple", instrument_id=str(self.config.instrument_id),
            context={"current_equity":equity,"current_gross_exposure":gross,
                     "reserved_open_order_exposure":reserved,"target_notional":decision.target_notional,
                     "quantity":quantity.as_double(),"actual_notional":minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._bars_in_position = 0
