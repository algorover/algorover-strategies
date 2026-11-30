from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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


STRATEGY_SLUG = "dynamic-smma-sma-crossover"


def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def crossunder(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""
    return previous_fast >= previous_slow and fast < slow


def fmz_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> str | None:
    """Return the directional entry action produced by the PineScript crosses."""
    if crossover(previous_fast, previous_slow, fast, slow):
        return "ENTER_LONG"
    if crossunder(previous_fast, previous_slow, fast, slow):
        return "ENTER_SHORT"
    return None


class _RollingSma:
    """Maintain a fixed-size simple moving average from close prices."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class DynamicSmmaSmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 440810 moving-average crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 20
    slow_length: PositiveInt = 50
    take_profit_ticks: PositiveInt = 150
    warmup_days: PositiveInt = 51
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.446442


class DynamicSmmaSmaCrossover(Strategy):
    """Bar-based migration of the executable PineScript in FMZ strategy 440810.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the former fixed quantity maps to ``order_fraction``). A
    reversal cancels the take-profit, closes reduce-only, and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. The source stop expression is
    never available, so V3 adds ``stop_loss_pct``: a completed bar breaching the percentage
    from the actual average entry price cancels orders and closes reduce-only, latching
    until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, guarded close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicSmmaSmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast length must be less than slow length")
        self.instrument: Instrument | None = None
        self.fast_sma = _RollingSma(config.fast_length)
        self.slow_sma = _RollingSma(config.slow_length)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self._entry_sides: dict[object, OrderSide] = {}
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        if trade:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            in_position = is_long or is_short
            stop_hit = in_position and self._stop_hit(
                bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            )
            if (self._exit_pending or stop_hit) and self._latch_exit(in_position):
                trade = False
        self.fast_sma.update_raw(close)
        self.slow_sma.update_raw(close)
        if not self.fast_sma.initialized or not self.slow_sma.initialized:
            return

        fast = self.fast_sma.value
        slow = self.slow_sma.value
        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self.previous_fast = fast
        self.previous_slow = slow
        if not trade or previous_fast is None or previous_slow is None:
            return
        if self._entry_sides or self._pending_entry is not None:
            return

        action = fmz_signal(previous_fast, previous_slow, fast, slow)
        if action == "ENTER_LONG":
            self._change_direction(OrderSide.BUY, close)
        elif action == "ENTER_SHORT":
            self._change_direction(OrderSide.SELL, close)

    def _change_direction(self, side: OrderSide, price: float) -> None:
        is_opposite = (
            side == OrderSide.BUY
            and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            side == OrderSide.SELL
            and self.portfolio.is_net_long(self.config.instrument_id)
        )
        if is_opposite:
            # Existing take-profit orders must not survive a direction reversal.
            self._pending_entry = (side, price)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_sides[order.client_order_id] = side
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        side = self._entry_sides.pop(event.client_order_id, None)
        if side is None or self.instrument is None:
            return
        # Pine profit values are tick distances measured from the actual entry fill.
        tick_distance = (
            self.instrument.price_increment.as_double() * self.config.take_profit_ticks
        )
        fill_price = event.last_px.as_double()
        target = fill_price + tick_distance if side == OrderSide.BUY else fill_price - tick_distance
        exit_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
        take_profit = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=event.last_qty,
            price=self.instrument.make_price(target),
            reduce_only=True,
        )
        self.submit_order(take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._pending_entry is None:
            return
        side, price = self._pending_entry
        self._pending_entry = None
        if self.instrument is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _quantity(self, price: float):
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

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_sma.reset()
        self.slow_sma.reset()
        self.previous_fast = None
        self.previous_slow = None
        self._entry_sides.clear()
        self._pending_entry = None
        self._exit_pending = False
