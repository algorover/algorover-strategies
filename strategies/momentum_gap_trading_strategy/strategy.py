from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "momentum-gap-trading-strategy"


@dataclass(frozen=True)
class SignalSnapshot:
    """Return structure for one completed-bar indicator update."""

    gap_ratio: float | None
    signal: float | None
    direction: int


class PositionState(Enum):
    """Represent the position states used by the FMZ lifecycle."""

    FLAT = "flat"
    LONG = "long"
    SHORT = "short"


class TradeAction(Enum):
    """Represent the order action selected after a completed source bar."""

    NONE = "none"
    ENTER_LONG = "enter_long"
    EXIT_LONG = "exit_long"
    REVERSE_SHORT = "reverse_short"


def decide_action(*, direction: int, position: PositionState, long_only: bool) -> TradeAction:
    """Return the FMZ order action for the current signal and position state.

    A positive direction means the signal rose from the previous completed bar;
    a negative direction means it fell. The original short entry only reverses
    an existing long and never opens a short directly from flat.
    """
    if position is PositionState.FLAT and direction > 0:
        return TradeAction.ENTER_LONG
    if position is PositionState.LONG and direction < 0:
        return TradeAction.EXIT_LONG if long_only else TradeAction.REVERSE_SHORT
    return TradeAction.NONE


class _GapMomentumState:
    """Maintain the rolling FMZ gap ratio and its simple moving average."""

    def __init__(self, period: int, signal_period: int) -> None:
        self._period = period
        self._signal_period = signal_period
        self._gap_ups: deque[float] = deque(maxlen=period)
        self._gap_downs: deque[float] = deque(maxlen=period)
        self._ratios: deque[float] = deque(maxlen=signal_period)
        self._previous_close: float | None = None
        self._previous_signal: float | None = None

    def update_values(self, *, open_: float, close: float) -> SignalSnapshot:
        """Update from bar prices and return ratio, signal, and slope direction."""
        if self._previous_close is None:
            self._previous_close = close
            return SignalSnapshot(None, None, 0)

        gap = open_ - self._previous_close
        self._previous_close = close
        self._gap_ups.append(gap if gap > 0.0 else 0.0)
        self._gap_downs.append(-gap if gap < 0.0 else 0.0)
        if len(self._gap_ups) < self._period:
            return SignalSnapshot(None, None, 0)

        gaps_up = sum(self._gap_ups)
        gaps_down = sum(self._gap_downs)
        gap_ratio = 1.0 if gaps_down == 0.0 else 100.0 * gaps_up / gaps_down
        self._ratios.append(gap_ratio)
        if len(self._ratios) < self._signal_period:
            return SignalSnapshot(gap_ratio, None, 0)

        signal = sum(self._ratios) / self._signal_period
        direction = 0
        if self._previous_signal is not None:
            direction = 1 if signal > self._previous_signal else -1 if signal < self._previous_signal else 0
        self._previous_signal = signal
        return SignalSnapshot(gap_ratio, signal, direction)

    def update(self, bar: Bar) -> SignalSnapshot:
        """Update from a NautilusTrader bar and return the signal snapshot."""
        return self.update_values(open_=bar.open.as_double(), close=bar.close.as_double())


class MomentumGapTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 40
    signal_period: PositiveInt = 20
    long_only: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 61
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class MomentumGapTradingStrategy(Strategy):
    """Trade the FMZ gap-momentum signal on completed daily bars.

    Market orders submitted after a completed bar are eligible for the next
    market event, preserving the source comments that entries occur at the
    next open.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed 1-unit order maps to
    ``order_fraction``). With ``long_only`` disabled the source reversal to short closes
    the long reduce-only first and opens the short only from ``on_position_closed``
    once flat with no pending orders. The source has no loss exit, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    every completed bar; it cancels open orders and closes reduce-only, latching until
    actually flat with nothing pending. A net position without a strategy position
    record (or a short while ``long_only``) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, avg_px_open stop, exit latch and reduce-only shutdown.
    """

    def __init__(self, config: MomentumGapTradingStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._signal_state = _GapMomentumState(config.period, config.signal_period)
        self._instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.last_signal = SignalSnapshot(None, None, 0)

    def _validate_config(self) -> None:
        required_bars = self.config.period + self.config.signal_period + 1
        required = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

    @property
    def instrument(self) -> Instrument | None:
        return self._instrument

    def on_start(self) -> None:
        instrument = self.cache.instrument(self.config.instrument_id)
        if instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self._instrument = instrument
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal_state.update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self._instrument is None:
            return
        self.last_signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A short is only legitimate as the source reversal with long_only disabled.
        stop_hit = (is_short and self.config.long_only) or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self.last_signal.direction == 0 or self._has_pending():
            return
        position = (
            PositionState.LONG if is_long else PositionState.SHORT if is_short else PositionState.FLAT
        )
        action = decide_action(
            direction=self.last_signal.direction,
            position=position,
            long_only=self.config.long_only,
        )
        self._execute(action, bar.close.as_double())

    def _advance(self, bar: Bar) -> SignalSnapshot:
        return self._signal_state.update(bar)

    def _execute(self, action: TradeAction, price: float) -> None:
        """Submit the selected action; a reversal closes first and shorts once flat."""
        if action is TradeAction.NONE:
            return
        if action is TradeAction.EXIT_LONG:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action is TradeAction.REVERSE_SHORT:
            # Close first; the short opens only once flat (on_position_closed).
            self._deferred_entry = (OrderSide.SELL, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(OrderSide.BUY, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
