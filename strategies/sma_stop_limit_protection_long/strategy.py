from __future__ import annotations

from datetime import timedelta
import math

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "sma-stop-limit-protection-long"


class SmaStopLimitProtectionLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.17
    fast_period: PositiveInt = 20
    slow_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 4.0
    stop_limit_loss_pct: PositiveFloat = 4.5


class SmaStopLimitProtectionLong(Strategy):
    """Enter when SMA20 rises above SMA50; trigger a sell at 4% below the actual fill with a limit 4.5% below it; exit on the reverse signal."""

    def __init__(self, config: SmaStopLimitProtectionLongConfig) -> None:
        super().__init__(config)
        if config.bar_type.instrument_id != config.instrument_id:
            raise ValueError("bar_type must match instrument_id")
        if not 1.0 <= config.leverage or not config.order_fraction <= config.max_total_exposure_fraction <= 1.0:
            raise ValueError("invalid leverage or single-position exposure envelope")
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be below slow_period")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not config.stop_loss_pct < config.stop_limit_loss_pct < 100:
            raise ValueError("stop limit must be below the sell trigger")
        self.instrument = None
        self._exit_pending = False
        self._sizing_blocked = False
        self._previous_signal = False
        self._fast = SimpleMovingAverage(int(config.fast_period))
        self._slow = SimpleMovingAverage(int(config.slow_period))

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
        if self._position() is not None and not any("protection" in (o.tags or []) for o in self._orders()):
            self._exit()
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
            previous = self._previous_signal
            self._advance(data)
            self._previous_signal = previous

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        close = float(bar.close)
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in (bar.close, bar.high, bar.low)) or not float(bar.low) <= close <= float(bar.high):
            self._exit()
            return
        entry, leave, trigger = self._advance(bar)
        if self._exit_pending:
            self._exit()
            return
        orders = self._orders()
        position = self._position()
        if position is not None:
            if not position.is_long or leave:
                self._exit()
                return
            self._protect(position)
            return
        # Do not open against another strategy's net position or an unacknowledged order.
        if orders or self._sizing_blocked or not self.portfolio.is_flat(self.config.instrument_id) or not entry:
            return
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def _advance(self, bar):
        self._fast.update_raw(float(bar.close))
        self._slow.update_raw(float(bar.close))
        if not self._slow.initialized:
            return False, False, None
        signal = self._fast.value > self._slow.value
        entry, leave = signal and not self._previous_signal, not signal and self._previous_signal
        self._previous_signal = signal
        return entry, leave, None

    def _protect(self, position) -> None:
        if self._exit_pending:
            self._exit()
            return
        orders = self._orders()
        protection = [o for o in orders if "protection" in (o.tags or [])]
        if len(protection) == 1 and protection[0].leaves_qty == position.quantity:
            return
        if protection:
            # Partial fills may resize a position; replace only after cancellation is acknowledged.
            for order in protection:
                self.cancel_order(order)
            return
        if not position.is_long or not math.isfinite(float(position.avg_px_open)) or float(position.avg_px_open) <= 0:
            self._exit()
            return
        average = float(position.avg_px_open)
        trigger = self.instrument.make_price(average * (1.0 - self.config.stop_loss_pct / 100.0))
        if float(trigger) <= 0:
            self._exit()
            return
        order = self.order_factory.stop_limit(
            instrument_id=self.config.instrument_id, order_side=OrderSide.SELL,
            quantity=position.quantity, trigger_price=trigger, reduce_only=True, tags=["protection"],
            price=self.instrument.make_price(average * (1.0 - self.config.stop_limit_loss_pct / 100.0)),
        )
        self.submit_order(order)

    def on_position_opened(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            position = self._position()
            if position is not None:
                self._protect(position)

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

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        position = self._position()
        if self._exit_pending:
            return
        if position is not None:
            self._protect(position)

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
        self._previous_signal = False
        self._exit_pending = False
        self._fast.reset()
        self._slow.reset()
