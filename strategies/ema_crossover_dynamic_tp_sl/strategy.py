from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover_direction(
    *,
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> OrderSide | None:
    """Return the entry side for an EMA crossover on a completed bar."""
    if current_fast > current_slow and previous_fast <= previous_slow:
        return OrderSide.BUY
    if current_fast < current_slow and previous_fast >= previous_slow:
        return OrderSide.SELL
    return None


def protective_prices(
    *,
    entry_price: float,
    entry_side: OrderSide,
    target_pips: float,
    stop_loss_pips: float,
    pip_value: float,
) -> tuple[float, float]:
    """Return ``(take_profit, stop_loss)`` from the signal close and pip size."""
    target_distance = target_pips * pip_value
    stop_distance = stop_loss_pips * pip_value
    if entry_side == OrderSide.BUY:
        return entry_price + target_distance, entry_price - stop_distance
    return entry_price - target_distance, entry_price + stop_distance


STRATEGY_SLUG = "ema-crossover-dynamic-tp-sl"


class EmaCrossoverDynamicTpSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the FMZ EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 10
    slow_ema_period: PositiveInt = 26
    target_pips: PositiveFloat = 30.0
    stop_loss_pips: PositiveFloat = 10.0
    pip_tick_multiplier: PositiveFloat = 10.0
    warmup_days: PositiveInt = 26
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class EmaCrossoverDynamicTpSl(Strategy):
    """Trade EMA crossovers one at a time with fixed pip-based exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the fixed one-unit quantity).
    After the entry is fully filled, a reduce-only take-profit limit and stop-market sized
    from the actual position are placed around the signal close. A position found without
    a recorded protective stop (e.g. after a restart, or after the stop was canceled) gets
    fresh protection rebuilt from the cached ``avg_px_open`` with the preset pip distances;
    a net position without a strategy position record is closed through an exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, position-sized reduce-only
    protection, restart rebuild and exit latch.
    """

    def __init__(self, config: EmaCrossoverDynamicTpSlConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._entry_order_id = None
        self._entry_side: OrderSide | None = None
        self._signal_entry_price: float | None = None
        self._trade_active = False
        self._exit_orders: dict[object, object] = {}
        self._stop_order_id = None
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        required = self.config.bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError("warmup_days does not cover the slow EMA initialization")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.stop_loss_pips < 1.0:
            raise ValueError("stop_loss_pips must be at least 1")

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        indicators_ready = self.fast_ema.initialized and self.slow_ema.initialized
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value
        self._update_indicators(bar)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position:
            self._trade_active = True
            if self._entry_order_id is None and self._stop_order_id not in self._exit_orders:
                self._rebuild_protection(is_long=is_long)
            return
        if not indicators_ready or self._trade_active:
            return

        side = crossover_direction(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            current_fast=self.fast_ema.value,
            current_slow=self.slow_ema.value,
        )
        if side is None or self._has_pending():
            return

        # The source accepts no further crossover while its single trade is active.
        self._submit_entry(side, bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _submit_entry(self, side: OrderSide, signal_price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(signal_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self._entry_side = side
        self._signal_entry_price = signal_price
        self._trade_active = True
        self.submit_order(order)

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

    def on_order_filled(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            order = self.cache.order(event.client_order_id)
            if order is not None and not order.is_closed:
                return  # wait for the complete entry before sizing protection
            entry_side = self._entry_side
            signal_entry_price = self._signal_entry_price
            self._entry_order_id = None
            self._entry_side = None
            self._signal_entry_price = None
            if entry_side is not None and signal_entry_price is not None:
                self._submit_protective_orders(signal_entry_price, entry_side)
            return

        if event.client_order_id in self._exit_orders:
            filled_id = event.client_order_id
            for client_order_id, order in list(self._exit_orders.items()):
                if client_order_id != filled_id:
                    self.cancel_order(order)
            self._exit_orders.clear()
            self._stop_order_id = None
            self._trade_active = False

    def _position_quantity(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0].quantity if positions else None

    def _rebuild_protection(self, *, is_long: bool) -> None:
        """Re-place protection from the actual average entry, or exit if unknown."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._exit_orders.clear()
        self._submit_protective_orders(entry, OrderSide.BUY if is_long else OrderSide.SELL)

    def _submit_protective_orders(self, signal_price: float, entry_side: OrderSide) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity()
        if quantity is None:
            self._trade_active = False
            return
        take_profit, stop_loss = protective_prices(
            entry_price=signal_price,
            entry_side=entry_side,
            target_pips=self.config.target_pips,
            stop_loss_pips=self.config.stop_loss_pips,
            pip_value=(
                self.instrument.price_increment.as_double()
                * self.config.pip_tick_multiplier
            ),
        )
        if take_profit <= 0.0 or stop_loss <= 0.0:
            self._latch_exit(True)
            return
        exit_side = OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(take_profit),
            reduce_only=True,
        )
        stop_loss_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_loss),
            reduce_only=True,
        )
        self._exit_orders = {
            take_profit_order.client_order_id: take_profit_order,
            stop_loss_order.client_order_id: stop_loss_order,
        }
        self._stop_order_id = stop_loss_order.client_order_id
        self._trade_active = True
        self.submit_order(take_profit_order)
        self.submit_order(stop_loss_order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._exit_orders.clear()
        self._stop_order_id = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._trade_active = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _cancel_protective_orders(self) -> None:
        for order in self._exit_orders.values():
            self.cancel_order(order)
        self._exit_orders.clear()
        self._stop_order_id = None

    def on_order_rejected(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._entry_order_id = None
            self._entry_side = None
            self._signal_entry_price = None
            self._trade_active = False
        self._exit_orders.pop(event.client_order_id, None)

    def on_order_canceled(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._entry_order_id = None
            self._entry_side = None
            self._signal_entry_price = None
            self._trade_active = False
        self._exit_orders.pop(event.client_order_id, None)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._entry_order_id is None:
            self._trade_active = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._entry_order_id = None
        self._entry_side = None
        self._signal_entry_price = None
        self._trade_active = False
        self._exit_orders.clear()
        self._stop_order_id = None
        self._exit_pending = False
