from __future__ import annotations

from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-crossover-dynamic-exits"


class Signal(Enum):
    """Represent an action emitted after a completed source bar."""

    ENTER_LONG = "enter_long"
    EXIT_LONG = "exit_long"


def crossover_signal(
    previous_short: float,
    previous_medium: float,
    current_short: float,
    current_medium: float,
    close: float,
    current_long: float,
) -> Signal | None:
    """Return the literal Pine crossover action for one completed bar."""
    crossed_above = previous_short <= previous_medium and current_short > current_medium
    if crossed_above and close > current_long:
        return Signal.ENTER_LONG

    crossed_below = previous_short >= previous_medium and current_short < current_medium
    if crossed_below and close < current_long:
        return Signal.EXIT_LONG
    return None


def long_exit_prices(
    entry_price: float,
    price_increment: float,
    stop_loss_points: int,
    take_profit_points: int,
) -> tuple[float, float]:
    """Return the stop and target prices from Pine tick distances."""
    if price_increment <= 0.0:
        raise ValueError("Price increment must be positive")
    stop_price = entry_price - stop_loss_points * price_increment
    target_price = entry_price + take_profit_points * price_increment
    if stop_price <= 0.0:
        raise ValueError("Stop price must be positive")
    return stop_price, target_price


class TripleEmaCrossoverDynamicExitsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the triple-EMA long-only crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    medium_ema_period: PositiveInt = 15
    long_ema_period: PositiveInt = 50
    stop_loss_points: PositiveInt = 100
    take_profit_points: PositiveInt = 200
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223221


class TripleEmaCrossoverDynamicExits(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 473252.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 ETH
    order maps to order_fraction 0.00186017 of initial_capital 100000 at leverage 10
    (median ETH daily close 1860.17, 2026-05-22..2026-08-20). The source reduce-only
    tick-distance stop-market and take-profit limit remain the loss exit. A long
    position found without working protective orders (e.g. after a restart) gets them
    rebuilt from the actual average entry (``avg_px_open``); if that is not possible, or
    the position has no strategy record, or it is an unexpected short, open orders are
    cancelled and reduce-only closes latch until flat with nothing pending.
    """

    def __init__(self, config: TripleEmaCrossoverDynamicExitsConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self.short_ema = ExponentialMovingAverage(config.short_ema_period)
        self.medium_ema = ExponentialMovingAverage(config.medium_ema_period)
        self.long_ema = ExponentialMovingAverage(config.long_ema_period)
        self._previous_short: float | None = None
        self._previous_medium: float | None = None
        self._entry_order_id = None
        self._protective_orders: list[Order] = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_emas(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._signal(bar.close.as_double())
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending or is_short:
            # Long-only strategy: an unexpected short is closed, never held.
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        elif is_long and not self._has_pending() and not self._rebuild_protection():
            self._latch_exit(True)
            return
        if signal is Signal.ENTER_LONG:
            self._enter_long(bar.close.as_double())
        elif signal is Signal.EXIT_LONG and is_long:
            self.cancel_all_orders(trade_id)
            self._protective_orders = []
            self.close_all_positions(trade_id, reduce_only=True)

    def _signal(self, close: float) -> Signal | None:
        """Update the EMAs and return the source crossover action once warm."""
        previous_short = self._previous_short
        previous_medium = self._previous_medium
        self._update_emas(close)
        if previous_short is None or previous_medium is None or not self.long_ema.initialized:
            return None
        return crossover_signal(
            previous_short,
            previous_medium,
            self.short_ema.value,
            self.medium_ema.value,
            close,
            self.long_ema.value,
        )

    def _rebuild_protection(self) -> bool:
        """Re-arm the source tick-distance exits from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        self._protective_orders = []
        self._submit_protective_orders(float(positions[0].avg_px_open), positions[0].quantity)
        return bool(self._protective_orders)

    def _update_emas(self, close: float) -> None:
        """Update all EMAs and retain values for next-bar crossover detection."""
        self.short_ema.update_raw(close)
        self.medium_ema.update_raw(close)
        self.long_ema.update_raw(close)
        if self.short_ema.initialized and self.medium_ema.initialized:
            self._previous_short = self.short_ema.value
            self._previous_medium = self.medium_ema.value

    def _enter_long(self, price: float) -> bool:
        if self.portfolio.is_net_long(self.config.instrument_id) or self._has_pending():
            return False
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self.submit_order(order)
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_order_filled(self, event) -> None:
        """Attach tick-distance exits to the fill or cancel its sibling exit."""
        if event.client_order_id == self._entry_order_id:
            self._entry_order_id = None
            self._submit_protective_orders(event.last_px.as_double(), event.last_qty)
            return

        if not any(order.client_order_id == event.client_order_id for order in self._protective_orders):
            return
        for order in self._protective_orders:
            if order.client_order_id != event.client_order_id and order.is_open:
                self.cancel_order(order)
        self._protective_orders = []

    def _submit_protective_orders(self, entry_price: float, quantity) -> None:
        """Create the persistent stop-loss and take-profit after entry fills."""
        assert self.instrument is not None
        try:
            stop, target = long_exit_prices(
                entry_price,
                self.instrument.price_increment.as_double(),
                self.config.stop_loss_points,
                self.config.take_profit_points,
            )
            stop_price = self.instrument.make_price(stop)
            target_price = self.instrument.make_price(target)
        except ValueError as exc:
            self.log.warning(f"Unable to create protective prices: {exc}")
            return

        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=target_price,
            reduce_only=True,
        )
        self._protective_orders = [stop_order, target_order]
        self.submit_order_list(self.order_factory.create_list(self._protective_orders))

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_ema.reset()
        self.medium_ema.reset()
        self.long_ema.reset()
        self._previous_short = None
        self._previous_medium = None
        self._entry_order_id = None
        self._protective_orders = []
        self._exit_pending = False
