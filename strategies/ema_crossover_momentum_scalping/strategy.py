from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _EmaCross:
    """Track Pine-style crossovers between the fast and slow EMA series."""

    def __init__(self) -> None:
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None

    def update(self, fast: float, slow: float) -> tuple[bool, bool]:
        """Return crossover and crossunder flags in that order."""
        crossed_up = (
            self.previous_fast is not None
            and self.previous_slow is not None
            and fast > slow
            and self.previous_fast <= self.previous_slow
        )
        crossed_down = (
            self.previous_fast is not None
            and self.previous_slow is not None
            and fast < slow
            and self.previous_fast >= self.previous_slow
        )
        self.previous_fast = fast
        self.previous_slow = slow
        return crossed_up, crossed_down

    def reset(self) -> None:
        self.previous_fast = None
        self.previous_slow = None


def _protection_prices(
    entry_price: float,
    is_long: bool,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return the stop trigger and take-profit limit derived from the fill price."""
    direction = 1.0 if is_long else -1.0
    stop_price = entry_price * (1.0 - direction * stop_loss_pct / 100.0)
    take_profit_price = entry_price * (1.0 + direction * take_profit_pct / 100.0)
    return stop_price, take_profit_price


STRATEGY_SLUG = "ema-crossover-momentum-scalping"


class EmaCrossoverMomentumScalpingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_fast: PositiveInt = 9
    length_slow: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 0.7
    take_profit_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class EmaCrossoverMomentumScalping(Strategy):
    """Trade both EMA crossover directions with fill-price stop and profit exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces the fixed one-unit size). The
    source's doubled reversal order is replaced by a reduce-only close of the actual
    position followed by a new entry in ``on_position_closed`` only when flat with nothing
    pending. After the entry is fully filled, reduce-only stop and take-profit orders sized
    from the actual position are placed around its average fill price. A position found
    without a recorded protective stop (e.g. after a restart) gets protection rebuilt from
    the cached ``avg_px_open``; a net position without a strategy position record is
    closed through an exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    position-sized reduce-only protection, restart rebuild and exit latch.
    """

    def __init__(self, config: EmaCrossoverMomentumScalpingConfig) -> None:
        super().__init__(config)
        if config.length_fast >= config.length_slow:
            raise ValueError("length_fast must be less than length_slow")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        for name in ("stop_loss_pct", "take_profit_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.length_fast)
        self.slow_ema = ExponentialMovingAverage(config.length_slow)
        self._cross = _EmaCross()
        self._entry_order_id: ClientOrderId | None = None
        self._exit_order_ids: set[ClientOrderId] = set()
        self._stop_order_id: ClientOrderId | None = None
        self._entry_is_long = False
        self._exit_pending = False
        self._deferred_entry: tuple[bool, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        crossed_up, crossed_down = self._update(bar)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return
        # A deferred reversal belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._entry_order_id is not None:
            return

        if crossed_up and not is_long:
            go_long = True
        elif crossed_down and not is_short:
            go_long = False
        else:
            if in_position and self._stop_order_id not in self._exit_order_ids:
                self._rebuild_protection(is_long=is_long)
            return
        close = bar.close.as_double()
        if in_position:
            # Close the actual position first; open the new side only once flat.
            self._deferred_entry = (go_long, close)
            self.cancel_all_orders(self.config.instrument_id)
            self._exit_order_ids.clear()
            self._stop_order_id = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._submit_entry(go_long, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        go_long, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(go_long, price)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update both EMAs and return source-equivalent directional signals."""
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return False, False
        return self._cross.update(self.fast_ema.value, self.slow_ema.value)

    def _submit_entry(self, is_long: bool, price: float) -> None:
        """Submit one managed-size opening order while flat."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if is_long else OrderSide.SELL,
            quantity=quantity,
        )
        self._entry_order_id = order.client_order_id
        self._entry_is_long = is_long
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

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id == self._entry_order_id:
            order = self.cache.order(event.client_order_id)
            if order is not None and not order.is_closed:
                return  # wait for the complete entry before sizing protection
            self._entry_order_id = None
            position = self._position()
            entry = float(position.avg_px_open) if position is not None else event.last_px.as_double()
            self._submit_protection(entry, self._entry_is_long)
            return
        if event.client_order_id in self._exit_order_ids:
            self.cancel_all_orders(self.config.instrument_id)
            self._exit_order_ids.clear()
            self._stop_order_id = None

    def on_order_rejected(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._entry_order_id = None
        self._exit_order_ids.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        if event.client_order_id == self._entry_order_id:
            self._entry_order_id = None
        self._exit_order_ids.discard(event.client_order_id)

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _rebuild_protection(self, *, is_long: bool) -> None:
        """Re-place protection from the actual average entry, or exit if unknown."""
        position = self._position()
        entry = float(position.avg_px_open) if position is not None else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._latch_exit(True)
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._exit_order_ids.clear()
        self._submit_protection(entry, is_long)

    def _submit_protection(self, entry_price: float, is_long: bool) -> None:
        """Submit reduce-only stop and limit orders sized from the actual position."""
        assert self.instrument is not None
        position = self._position()
        if position is None:
            return
        stop_price, take_profit_price = _protection_prices(
            entry_price,
            is_long,
            self.config.stop_loss_pct,
            self.config.take_profit_pct,
        )
        try:
            stop_trigger = self.instrument.make_price(stop_price)
            take_profit = self.instrument.make_price(take_profit_price)
        except ValueError:
            self._latch_exit(True)
            return

        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            trigger_price=stop_trigger,
            reduce_only=True,
        )
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            price=take_profit,
            reduce_only=True,
        )
        self._exit_order_ids = {
            stop_order.client_order_id,
            take_profit_order.client_order_id,
        }
        self._stop_order_id = stop_order.client_order_id
        self.submit_order(stop_order)
        self.submit_order(take_profit_order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._exit_order_ids.clear()
        self._stop_order_id = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._cross.reset()
        self._entry_order_id = None
        self._exit_order_ids.clear()
        self._stop_order_id = None
        self._entry_is_long = False
        self._exit_pending = False
        self._deferred_entry = None
