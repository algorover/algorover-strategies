from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "renko-reversal-tracking"

def reversal_signal(
    two_back_open: float,
    previous_open: float,
    previous_close: float,
    current_open: float,
    current_close: float,
) -> int:
    """Return 1 for the source long condition, -1 for short, or 0."""
    if (
        previous_open > previous_close
        and current_close > current_open
        and previous_open < two_back_open
    ):
        return 1
    if (
        previous_open < previous_close
        and current_close < current_open
        and previous_open > two_back_open
    ):
        return -1
    return 0


class RenkoReversalTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    brick_size_multiplier: float = 1.0
    use_stop_orders: bool = True
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RenkoReversalTracking(Strategy):
    """Track three-brick reversals using the source OHLC conditions.

    Opening orders (market or resting stop-market entries) go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A fresh signal
    cancels the prior entry instruction and closes an opposite position reduce-only; the
    replacement entry is deferred until the account is flat with no pending orders
    (``on_order_canceled`` / ``on_position_closed``), so a still-live entry or position is
    never replaced with exposure counted as 0. The source brick-distance stop-loss and
    take-profit trigger a reduce-only close that latches (cancel open orders, keep
    closing) until flat; a position without levels for its side (e.g. after a restart)
    is closed the same way because the brick distance cannot be rebuilt.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, deferred entry
    replacement/reversal, missing-level protection and exit latch.
    """

    def __init__(self, config: RenkoReversalTrackingConfig) -> None:
        super().__init__(config)
        if config.brick_size_multiplier < 0.0:
            raise ValueError("brick_size_multiplier must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[Bar] = deque(maxlen=3)
        self._exit_side = 0
        self._take_profit: float | None = None
        self._stop_loss: float | None = None
        self._pending_entry: tuple[OrderSide, float, float | None] | None = None
        self._exit_pending = False
        self._stopping = False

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
            self._bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred entry belongs to the bar that produced it only.
        self._pending_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exiting = False
        if self._exit_pending:
            exiting = self._latch_exit(in_position)
        elif in_position and self._exit_triggered(bar, is_long=is_long):
            self._clear_exit_levels()
            exiting = self._latch_exit(in_position)

        self._bars.append(bar)
        if exiting or len(self._bars) < 3:
            return

        two_back, previous, current = self._bars
        signal = reversal_signal(
            two_back.open.as_double(),
            previous.open.as_double(),
            previous.close.as_double(),
            current.open.as_double(),
            current.close.as_double(),
        )
        if signal == 0:
            return

        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        brick_size = abs(previous.open.as_double() - previous.close.as_double())
        self._set_exit_levels(signal, current.close.as_double(), brick_size)

        # Pine replaces the prior entry instruction when a fresh reversal appears.
        self.cancel_all_orders(trade_id)
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        opposite_open = (signal == 1 and is_short) or (signal == -1 and is_long)
        if opposite_open:
            self.close_all_positions(trade_id, reduce_only=True)

        stop_price = two_back.open.as_double() if self.config.use_stop_orders else None
        entry = (side, current.close.as_double(), stop_price)
        if opposite_open or self._has_pending():
            # Open only once the close and the cancelled entry are no longer live.
            self._pending_entry = entry
            return
        self._enter(*entry)

    def on_order_canceled(self, event) -> None:
        self._submit_pending_entry()

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._submit_pending_entry()

    def _submit_pending_entry(self) -> None:
        """Submit a deferred entry only when flat with no pending orders."""
        if self._stopping or self._pending_entry is None:
            return
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        entry = self._pending_entry
        self._pending_entry = None
        self._enter(*entry)

    def _set_exit_levels(self, signal: int, close: float, brick_size: float) -> None:
        self._exit_side = signal
        if signal == 1:
            self._take_profit = close + brick_size * self.config.brick_size_multiplier
            self._stop_loss = close - brick_size
        else:
            self._take_profit = close - brick_size * self.config.brick_size_multiplier
            self._stop_loss = close + brick_size

    def _exit_triggered(self, bar: Bar, *, is_long: bool) -> bool:
        if self._take_profit is None or self._stop_loss is None:
            # Position without recorded brick levels (e.g. restart): exit, never hold unprotected.
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            if self._exit_side != 1:
                return True
            return low <= self._stop_loss or high >= self._take_profit
        if self._exit_side != -1:
            return True
        return high >= self._stop_loss or low <= self._take_profit

    def _clear_exit_levels(self) -> None:
        self._exit_side = 0
        self._take_profit = None
        self._stop_loss = None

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, reference_price: float, stop_price: float | None) -> None:
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        if stop_price is None:
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        else:
            order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop_price),
            )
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

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._clear_exit_levels()
        self._pending_entry = None
        self._exit_pending = False
        self._stopping = False
