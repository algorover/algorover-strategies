from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _next_barssince(previous: int | None, condition: bool) -> int | None:
    """Return Pine-compatible bars since a condition was last true."""
    if condition:
        return 0
    if previous is None:
        return None
    return previous + 1


@dataclass
class PierceMASignalState:
    """Track the nested Pine ``barssince`` series used by the FMZ signal."""

    previous_ema_1: float | None = None
    previous_ema_2: float | None = None
    since_descent: int | None = None
    since_start_up: int | None = None
    since_start_down: int | None = None
    since_max_ascent: int | None = None
    since_max_descent: int | None = None

    def update(self, ema_1: float, ema_2: float) -> int:
        """Return 1 for long, -1 for short, or 0 after advancing one bar."""
        has_previous = self.previous_ema_1 is not None and self.previous_ema_2 is not None
        ascent = has_previous and self.previous_ema_1 < ema_1
        descent = has_previous and self.previous_ema_1 > ema_1
        self.since_descent = _next_barssince(self.since_descent, descent)

        time_since_ascent_start = self.since_descent if ascent else 0
        start_up = time_since_ascent_start is not None and time_since_ascent_start < 1
        start_down = not start_up

        previous_ascent_counter = self.since_start_up
        previous_descent_counter = self.since_start_down
        self.since_start_up = _next_barssince(self.since_start_up, start_up)
        self.since_start_down = _next_barssince(self.since_start_down, start_down)

        max_ascent = (
            previous_ascent_counter is not None
            and self.since_start_up is not None
            and previous_ascent_counter > self.since_start_up
            and previous_ascent_counter > 10
        )
        max_descent = (
            previous_descent_counter is not None
            and self.since_start_down is not None
            and previous_descent_counter > self.since_start_down
            and previous_descent_counter > 5
        )
        self.since_max_ascent = _next_barssince(self.since_max_ascent, max_ascent)
        self.since_max_descent = _next_barssince(self.since_max_descent, max_descent)

        crossed_up = (
            has_previous and self.previous_ema_1 <= self.previous_ema_2 and ema_1 > ema_2
        )
        crossed_down = (
            has_previous and self.previous_ema_1 >= self.previous_ema_2 and ema_1 < ema_2
        )
        self.previous_ema_1 = ema_1
        self.previous_ema_2 = ema_2

        if crossed_up and self.since_max_descent is not None and self.since_max_descent > 3:
            return 1
        if crossed_down and self.since_max_ascent is not None and self.since_max_ascent > 3:
            return -1
        return 0


STRATEGY_SLUG = "momentum-crossover-strategy-based-on-exponential-moving-average"


class MomentumCrossoverEmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length_0: PositiveInt = 2
    length_1: PositiveInt = 10
    length_2: PositiveInt = 20
    length_3: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.009008


class MomentumCrossoverEmaStrategy(Strategy):
    """Trade the FMZ PierceMAStrat EMA crosses and duration filters.

    The first and fourth EMAs are retained because the source computes and
    plots them, while only the second and third EMAs drive orders. Opposite
    entries reverse the current net position; the source defines no bracket or
    other independent exit.

    Strategy Refactor V3: the source fixed one-unit quantity is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps one SOL at the benchmark-window median daily close).
    A reversal closes reduce-only first and opens the opposite side only once
    ``on_position_closed`` proves the account flat with nothing pending (same bar
    only). An added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending. A net position without a strategy position record
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch; ``order_quantity`` removed.
    """

    def __init__(self, config: MomentumCrossoverEmaConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_0 = ExponentialMovingAverage(int(config.length_0))
        self._ema_1 = ExponentialMovingAverage(int(config.length_1))
        self._ema_2 = ExponentialMovingAverage(int(config.length_2))
        self._ema_3 = ExponentialMovingAverage(int(config.length_3))
        self._signal_state = PierceMASignalState()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance_signal(bar.close.as_double())
        self._trade(bar, signal)

    def _trade(self, bar: Bar, signal: int) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal == 0 or self._has_pending_orders():
            return

        close = bar.close.as_double()
        if signal > 0 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal < 0 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current net position; the opposite entry waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending_orders() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance_signal(self, close: float) -> int:
        self._ema_0.update_raw(close)
        self._ema_1.update_raw(close)
        self._ema_2.update_raw(close)
        self._ema_3.update_raw(close)
        if not (self._ema_1.initialized and self._ema_2.initialized):
            return 0
        return self._signal_state.update(float(self._ema_1.value), float(self._ema_2.value))

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, order_side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_0.reset()
        self._ema_1.reset()
        self._ema_2.reset()
        self._ema_3.reset()
        self._signal_state = PierceMASignalState()
        self._exit_pending = False
        self._deferred_entry = None
