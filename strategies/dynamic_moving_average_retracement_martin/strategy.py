from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal, Sequence

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


TradingMode = Literal["Long", "Short", "BiDir"]
STRATEGY_SLUG = "dynamic-moving-average-retracement-martin"


def sma_state(closes: Sequence[float], fast_period: int, slow_period: int) -> int:
    """Return 1 above, -1 below, or 0 when equal or not initialized."""
    if fast_period <= 0 or slow_period <= 0 or len(closes) < slow_period:
        return 0
    fast = sum(closes[-fast_period:]) / fast_period
    slow = sum(closes[-slow_period:]) / slow_period
    if fast > slow:
        return 1
    if fast < slow:
        return -1
    return 0


def action_for_state(position_side: int, state: int, trading_mode: TradingMode) -> str:
    """Return the source-equivalent action for the current position and SMA state."""
    if position_side > 0:
        return "close" if state < 0 else "add_long"
    if position_side < 0:
        return "close" if state > 0 else "add_short"
    if state > 0 and trading_mode in ("Long", "BiDir"):
        return "enter_long"
    if state < 0 and trading_mode in ("Short", "BiDir"):
        return "enter_short"
    return "hold"


class DynamicMovingAverageRetracementMartinConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 3
    slow_period: PositiveInt = 8
    take_profit_factor: PositiveFloat = 1.03
    stop_loss_factor: PositiveFloat = 0.95
    trading_mode: TradingMode = "Long"
    max_entries: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.112


class DynamicMovingAverageRetracementMartin(Strategy):
    """Daily dual-SMA state strategy with source-equivalent repeated entries.

    FMZ 433071 resets its threshold variables to zero on every bar. For positive
    prices, the threshold clause is therefore always true, and an open position
    exits only when the slow/fast SMA state reverses. Until reversal, the same
    entry ID is submitted once per bar up to Pine's pyramiding limit of five.
    The take-profit and stop-loss factors remain configurable to preserve the
    source interface, but they cannot affect orders under the source semantics.

    Strategy Refactor V3: every leg (first entry and each add) is one equal
    ``order_fraction`` of ``initial_capital x leverage`` sized through the shared
    managed decision with the Runtime snapshot (current equity, filled gross and
    reserved opening orders). Legs are bounded by ``max_entries`` and the static
    invariant ``order_fraction x max_entries <= max_total_exposure_fraction <= 1``.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed per-leg sizing, stop_loss_pct
    loss exit and exit latch.
    """

    def __init__(self, config: DynamicMovingAverageRetracementMartinConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.trading_mode not in ("Long", "Short", "BiDir"):
            raise ValueError("trading_mode must be Long, Short, or BiDir")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=int(config.slow_period))
        self._entry_count = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._closes.append(bar.close.as_double())
        state = sma_state(
            list(self._closes),
            int(self.config.fast_period),
            int(self.config.slow_period),
        )

        position_side = 0
        if self.portfolio.is_net_long(self.config.instrument_id):
            position_side = 1
        elif self.portfolio.is_net_short(self.config.instrument_id):
            position_side = -1
        if self._exit_pending or (
            position_side != 0
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=position_side > 0)
        ):
            if self._latch_exit(position_side != 0):
                return
            position_side = 0

        if len(self._closes) < int(self.config.slow_period) or self._has_pending():
            return
        if position_side == 0:
            # Flat with nothing pending: a new position starts a new leg count.
            self._entry_count = 0
        action = action_for_state(position_side, state, self.config.trading_mode)

        if action == "close":
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
            return
        if action in ("enter_long", "enter_short"):
            side = OrderSide.BUY if action == "enter_long" else OrderSide.SELL
            self._submit_entry(side, bar.close.as_double())
            return
        if action in ("add_long", "add_short") and self._entry_count < int(self.config.max_entries):
            side = OrderSide.BUY if action == "add_long" else OrderSide.SELL
            self._submit_entry(side, bar.close.as_double())

    def _has_pending(self) -> bool:
        """Return whether this strategy has an order awaiting a terminal state."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Return whether a completed bar breaches the stop from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._entry_count = 0
        return False

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed leg and count accepted local submissions."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_count += 1

    def _quantity(self, price: float):
        """Size one leg from the Runtime snapshot; filled legs and reservations count."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._entry_count = 0
        self._exit_pending = False
