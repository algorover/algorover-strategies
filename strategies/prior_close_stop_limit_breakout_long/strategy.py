from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "prior-close-stop-limit-breakout-long"


class PriorCloseStopLimitBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.104
    lookback: PositiveInt = 20
    entry_offset_pct: PositiveFloat = 0.2
    hold_bars: PositiveInt = 12
    entry_ttl_bars: PositiveInt = 5
    entry_limit_offset_pct: PositiveFloat = 0.4


class PriorCloseStopLimitBreakoutLong(Strategy):
    """Trigger above the prior 20 closes plus 0.2%, cap entry 0.4% above the trigger; expire after five bars and exit after twelve holding bars."""

    def __init__(self, config: PriorCloseStopLimitBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must match instrument_id")
        if not 1.0 <= config.leverage or not config.order_fraction <= config.max_total_exposure_fraction <= 1.0:
            raise ValueError("invalid leverage or single-position exposure envelope")

        if not math.isfinite(config.entry_offset_pct):
            raise ValueError("entry_offset_pct must be finite")
        if not math.isfinite(config.entry_limit_offset_pct):
            raise ValueError("entry_limit_offset_pct must be finite")
        self._bar_duration_ns = int(config.bar_type.spec.timedelta.value)
        self.instrument = None
        self._exit_pending = False
        self._sizing_blocked = False
        self._bar_index = 0
        self._expirations = {}
        self._window = deque(maxlen=int(config.lookback))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
            self.log.error("A linear instrument is required")
            self.stop()
            return
        # Cancel stale openings before managing restored positions.
        for order in self._orders():
            if not order.is_reduce_only:
                self.cancel_order(order)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _orders(self):
        kwargs = dict(instrument_id=self.config.instrument_id, strategy_id=self.id)
        orders = self.cache.orders_open(**kwargs) + self.cache.orders_inflight(**kwargs)
        return list({order.client_order_id: order for order in orders}.values())

    def _position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return positions[0] if positions else None

    def _exit(self) -> None:
        self._exit_pending = True
        orders = self._orders()
        for order in orders:
            if "exit" not in (order.tags or []):
                self.cancel_order(order)
        position = self._position()
        if position is not None and not any("exit" in (o.tags or []) for o in orders):
            self.submit_order(self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if position.is_long else OrderSide.BUY,
                quantity=position.quantity, reduce_only=True, tags=["exit"],
            ))
        if position is None and not orders:
            self._exit_pending = False

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type and math.isfinite(float(data.close)) and float(data.close) > 0:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        close = float(bar.close)
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in (bar.close, bar.high, bar.low)) or not float(bar.low) <= close <= float(bar.high):
            self._exit()
            return
        self._bar_index += 1
        entry, leave, trigger = self._advance(bar)
        if self._exit_pending:
            self._exit()
            return
        orders = self._orders()
        for order in orders:
            if self._expirations.get(order.client_order_id, math.inf) <= self._bar_index:
                self.cancel_order(order)
        active_ids = {order.client_order_id for order in orders}
        self._expirations = {key: value for key, value in self._expirations.items() if key in active_ids}
        position = self._position()
        if position is not None:
            if not position.is_long or leave or bar.ts_event - position.ts_opened >= self.config.hold_bars * self._bar_duration_ns:
                self._exit()
                return

            return
        # Do not open against another strategy's net position or an unacknowledged order.
        if orders or self._sizing_blocked or not self.portfolio.is_flat(self.config.instrument_id) or not entry:
            return
        trigger_price = self.instrument.make_price(trigger)
        if float(trigger_price) <= close:
            return
        quantity = self._qty(trigger * (1.0 + self.config.entry_limit_offset_pct / 100.0))
        if quantity is None:
            return
        order = self.order_factory.stop_limit(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY,
            quantity=quantity, trigger_price=trigger_price,
            price=self.instrument.make_price(trigger * (1.0 + self.config.entry_limit_offset_pct / 100.0)),
        )
        self._expirations[order.client_order_id] = self._bar_index + self.config.entry_ttl_bars
        self.submit_order(order)

    def _advance(self, bar):
        trigger = max(self._window) * (1.0 + self.config.entry_offset_pct / 100.0) if len(self._window) == self.config.lookback else None
        self._window.append(float(bar.close))
        return trigger is not None, False, trigger


    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            if self._exit_pending:
                self._exit()

    def on_position_changed(self, event) -> None:
        self.on_position_opened(event)

    def on_order_rejected(self, event) -> None:
        # A rejected protective or exit order must never leave an unprotected owned position.
        if not self._exit_pending:
            self._exit()

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_expired(self, event) -> None:
        if self._position() is not None:
            self._exit()

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._exit()

    def on_stop(self) -> None:
        self._exit()
        self.unsubscribe_bars(self.config.bar_type)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            if error.code not in {OrderSizingErrorCode.INVALID_EXPOSURE_LIMIT, OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED}:
                self._sizing_blocked = True
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_reset(self) -> None:
        self._sizing_blocked = False
        self._exit_pending = False
        self._bar_index = 0
        self._expirations.clear()
        self._window.clear()
