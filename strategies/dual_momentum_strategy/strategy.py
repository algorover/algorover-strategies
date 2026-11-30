from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-momentum-strategy"

class DualMomentumSignal:
    """Calculate Pine-style momentum signals from completed bar closes."""

    def __init__(self, fast_period: int, slow_period: int) -> None:
        if fast_period <= 0 or slow_period <= 0:
            raise ValueError("Momentum periods must be positive")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.closes: deque[float] = deque(maxlen=max(fast_period, slow_period) + 1)

    @property
    def required_bars(self) -> int:
        """Return the bars needed for the longest Pine momentum lookback."""
        return max(self.fast_period, self.slow_period) + 1

    def update(self, close: float) -> tuple[bool, bool, bool, bool]:
        """Return long entry, long exit, short entry, and short exit flags."""
        self.closes.append(close)
        if len(self.closes) < self.required_bars:
            return False, False, False, False

        values = list(self.closes)
        fast_momentum = close - values[-self.fast_period - 1]
        slow_momentum = close - values[-self.slow_period - 1]
        enter_long = slow_momentum > 0.0 and fast_momentum > 0.0
        exit_long = slow_momentum < 0.0 or fast_momentum < 0.0
        enter_short = slow_momentum < 0.0 and fast_momentum < 0.0
        exit_short = slow_momentum > 0.0 or fast_momentum > 0.0
        return enter_long, exit_long, enter_short, exit_short


def source_target_position(
    current_position: int,
    signals: tuple[bool, bool, bool, bool],
    long_only: bool,
) -> int:
    """Return the source target as -1 for short, 0 for flat, or 1 for long."""
    enter_long, exit_long, enter_short, exit_short = signals
    if enter_long:
        return 1
    if enter_short and not long_only:
        return -1
    if current_position > 0 and exit_long:
        return 0
    if current_position < 0 and exit_short:
        return 0
    return current_position


def source_stop_price(entry_price: float, position_side: int, stop_loss_pct: float) -> float:
    """Return the fixed Pine stop price for a long or short entry."""
    if entry_price <= 0.0:
        raise ValueError("Entry price must be positive")
    if position_side not in (-1, 1):
        raise ValueError("Position side must be -1 or 1")
    distance = stop_loss_pct / 100.0
    return entry_price * (1.0 - distance) if position_side > 0 else entry_price * (1.0 + distance)


class DualMomentumStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 428081 dual momentum strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    fast_period: PositiveInt = 5
    slow_period: PositiveInt = 10
    long_only: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    use_stop_loss: bool = False
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class DualMomentumStrategy(Strategy):
    """Trade completed-bar dual momentum signals with an optional fixed stop.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy allocation of 100% of account equity at venue
    leverage 10 maps to ``leverage`` 10 x ``order_fraction`` 0.1). A side change closes
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. ``stop_loss_pct`` now always applies as a
    completed-bar stop from the actual average entry price (``use_stop_loss`` only adds
    the source resting stop order); stop and signal exits latch (cancel open orders, keep
    closing) until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    always-on stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMomentumStrategyConfig) -> None:
        super().__init__(config)
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type != requested:
            raise ValueError("Input bar type must match signal_bar_spec")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.signal_bar_type = requested
        self.instrument: Instrument | None = None
        self.signal = DualMomentumSignal(config.fast_period, config.slow_period)
        self.source_position = 0
        self.entry_order_sides: dict = {}
        self.stop_order_ids: set = set()
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signals = self.signal.update(bar.close.as_double())
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(),
            is_long=self.portfolio.is_net_long(self.config.instrument_id),
        ):
            self._exit_pending = True
        if self._exit_pending:
            self.source_position = 0
            self.stop_order_ids.clear()
            if self._latch_exit(in_position):
                return
        target = source_target_position(self.source_position, signals, self.config.long_only)
        if target != self.source_position:
            self._transition_to(target, bar.close.as_double())

    def _transition_to(self, target: int, close_price: float) -> None:
        """Flatten the old side reduce-only first; open the new side only when flat."""
        self.source_position = 0
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.stop_order_ids.clear()
            if target == 0:
                self._latch_exit(True)
                return
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (target, close_price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if target != 0 and not self._has_pending() and self._submit_entry(target, close_price):
            self.source_position = target

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if self._submit_entry(target, price):
            self.source_position = target

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on completed bars."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _submit_entry(self, position_side: int, close_price: float) -> bool:
        """Submit the managed market entry and report success."""
        if self.instrument is None or close_price <= 0.0:
            return False
        quantity = self._qty(close_price)
        if quantity is None:
            return False
        side = OrderSide.BUY if position_side > 0 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.entry_order_sides[order.client_order_id] = position_side
        self.submit_order(order)
        return True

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
        """Install the source stop after an entry or mark a stopped position flat."""
        position_side = self.entry_order_sides.pop(event.client_order_id, None)
        if position_side is not None:
            if self.config.use_stop_loss and not self._exit_pending:
                self._submit_stop(event.last_px.as_double(), event.last_qty, position_side)
            return
        if event.client_order_id in self.stop_order_ids:
            self.stop_order_ids.discard(event.client_order_id)
            self.source_position = 0

    def _submit_stop(self, entry_price: float, quantity, position_side: int) -> None:
        """Submit the fixed stop order corresponding to the filled entry side."""
        if self.instrument is None:
            return
        stop_price = source_stop_price(entry_price, position_side, self.config.stop_loss_pct)
        stop_side = OrderSide.SELL if position_side > 0 else OrderSide.BUY
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=stop_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        self.stop_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = DualMomentumSignal(self.config.fast_period, self.config.slow_period)
        self.source_position = 0
        self.entry_order_sides.clear()
        self.stop_order_ids.clear()
        self._exit_pending = False
        self._deferred_entry = None
