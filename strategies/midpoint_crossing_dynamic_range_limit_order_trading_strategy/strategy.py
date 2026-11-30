from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SignalSide = Literal[-1, 0, 1]

STRATEGY_SLUG = "midpoint-crossing-dynamic-range-limit-order-trading-strategy"


class DynamicRange:
    """Track the source rolling high, low, and midpoint values."""

    def __init__(self, lookback: int) -> None:
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        self.lookback = lookback
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self.bars_seen = 0
        self.high: float | None = None
        self.low: float | None = None
        self.midpoint: float | None = None

    def update(self, high: float, low: float) -> None:
        """Update values after a completed bar, matching the source index guard."""
        self._highs.append(high)
        self._lows.append(low)
        self.bars_seen += 1
        if self.bars_seen <= self.lookback:
            return
        self.high = max(self._highs)
        self.low = min(self._lows)
        self.midpoint = (self.high + self.low) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.bars_seen = 0
        self.high = None
        self.low = None
        self.midpoint = None


def source_signal(
    *,
    previous_close: float,
    previous_midpoint: float,
    close: float,
    midpoint: float,
    in_session: bool,
) -> SignalSide:
    """Return the Pine crossover direction as -1, 0, or 1."""
    if not in_session:
        return 0
    if close > midpoint and previous_close <= previous_midpoint:
        return 1
    if close < midpoint and previous_close >= previous_midpoint:
        return -1
    return 0


def source_session_state(ts_event: int) -> tuple[bool, bool]:
    """Return `(entry_allowed, close_required)` for the source UTC bar clock."""
    timestamp = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
    minute_of_day = timestamp.hour * 60 + timestamp.minute
    start_minute = 9 * 60 + 30
    end_minute = 15 * 60
    return start_minute <= minute_of_day <= end_minute, minute_of_day >= end_minute


class MidpointCrossingDynamicRangeLimitOrderTradingStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable defaults from FMZ 488897."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 30
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00029


class MidpointCrossingDynamicRangeLimitOrderTradingStrategy(Strategy):
    """One-hour dynamic-range midpoint crossing strategy with bracket exits.

    Every midpoint limit entry is sized through the shared managed capital-fraction
    decision with the Runtime exposure snapshot, which counts the filled position and
    every resting opening limit (at most one per side, replaced as in the source).
    Venue stop/take-profit pairs at the fixed range levels and the 15:00 UTC session
    close are kept. An open position with no recorded protective pair (for example
    after a restart) is closed reduce-only through a persistent exit latch that
    cancels open orders and keeps closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces fixed
    ``quantity``), unprotected-position exit latch.
    """

    def __init__(
        self,
        config: MidpointCrossingDynamicRangeLimitOrderTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.dynamic_range = DynamicRange(config.lookback)
        self._previous_close: float | None = None
        self._previous_midpoint: float | None = None
        self._entry_levels: dict[object, tuple[float, float, SignalSide]] = {}
        self._pending_entry_by_side: dict[SignalSide, object] = {}
        self._protective_pairs: dict[object, tuple[object, object]] = {}
        self._exit_pending = False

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
        self.dynamic_range.update(bar.high.as_double(), bar.low.as_double())
        midpoint = self.dynamic_range.midpoint
        in_session, close_required = source_session_state(bar.ts_event)

        if allow_orders and (
            self._exit_pending
            or (self._has_open_position() and not self._protective_pairs)
        ):
            # Unprotected position (no recorded stop/target pair): exit, no entries.
            self._latch_exit()
        elif (
            allow_orders
            and not self._has_open_position()
            and self._previous_close is not None
            and self._previous_midpoint is not None
            and midpoint is not None
        ):
            signal = source_signal(
                previous_close=self._previous_close,
                previous_midpoint=self._previous_midpoint,
                close=close,
                midpoint=midpoint,
                in_session=in_session,
            )
            if signal != 0:
                assert self.dynamic_range.high is not None
                assert self.dynamic_range.low is not None
                self._submit_entry(
                    signal=signal,
                    midpoint=midpoint,
                    range_high=self.dynamic_range.high,
                    range_low=self.dynamic_range.low,
                )

        if allow_orders and close_required and not self._exit_pending and self._has_open_position():
            self._cancel_protective_orders()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._previous_close = close
        if self._has_open_position():
            # Pine clears the range variables while a trade is open.
            self._previous_midpoint = None
        else:
            self._previous_midpoint = midpoint

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self._entry_levels.clear()
        self._pending_entry_by_side.clear()
        self._protective_pairs.clear()
        if self._has_open_position():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_open_position(self) -> bool:
        return self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)

    def _submit_entry(
        self,
        *,
        signal: SignalSide,
        midpoint: float,
        range_high: float,
        range_low: float,
    ) -> None:
        """Replace the same-side source entry and retain fixed exit levels."""
        assert self.instrument is not None
        existing = self._pending_entry_by_side.get(signal)
        if existing is not None:
            self.cancel_order(existing)
            self._entry_levels.pop(existing.client_order_id, None)
        try:
            price = self.instrument.make_price(midpoint)
        except ValueError:
            self.log.warning("Entry price violates instrument precision")
            return
        quantity = self._qty(float(price))
        if quantity is None:
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
        )
        stop_price = range_low if signal == 1 else range_high
        take_profit_price = range_high if signal == 1 else range_low
        self._entry_levels[order.client_order_id] = (
            stop_price,
            take_profit_price,
            signal,
        )
        self._pending_entry_by_side[signal] = order
        self.submit_order(order)

    def _qty(self, price: float):
        """Use the Runtime snapshot; resting opening limits count as reserved exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_order_filled(self, event) -> None:
        """Attach source stop and take-profit orders after an entry fill."""
        levels = self._entry_levels.pop(event.client_order_id, None)
        if levels is None:
            pair = self._protective_pairs.pop(event.client_order_id, None)
            if pair is not None:
                first, second = pair
                sibling = second if first.client_order_id == event.client_order_id else first
                self.cancel_order(sibling)
                self._protective_pairs.pop(sibling.client_order_id, None)
            return

        stop_price, take_profit_price, signal = levels
        self._pending_entry_by_side.pop(signal, None)
        assert self.instrument is not None
        exit_side = OrderSide.SELL if signal == 1 else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.last_qty,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.last_qty,
            price=self.instrument.make_price(take_profit_price),
            reduce_only=True,
        )
        pair = (stop_order, take_profit_order)
        self._protective_pairs[stop_order.client_order_id] = pair
        self._protective_pairs[take_profit_order.client_order_id] = pair
        self.submit_order(stop_order)
        self.submit_order(take_profit_order)

    def _cancel_protective_orders(self) -> None:
        seen: set[object] = set()
        for first, second in self._protective_pairs.values():
            for order in (first, second):
                if order.client_order_id not in seen:
                    self.cancel_order(order)
                    seen.add(order.client_order_id)
        self._protective_pairs.clear()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.dynamic_range.reset()
        self._previous_close = None
        self._previous_midpoint = None
        self._entry_levels.clear()
        self._pending_entry_by_side.clear()
        self._protective_pairs.clear()
        self._exit_pending = False
