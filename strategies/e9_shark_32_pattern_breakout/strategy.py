from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class Shark32Decision:
    """Return the completed-bar pattern state and an optional entry side."""

    pattern_detected: bool
    entry_side: str | None
    pattern_high: float | None
    pattern_low: float | None
    upper_target: float | None
    lower_target: float | None


@dataclass(frozen=True)
class ExitLevels:
    """Return the limit and dynamically recalculated stop for one position side."""

    limit_price: float
    stop_price: float


class Shark32Model:
    """Evaluate the Pine pattern, locked levels, and close crossovers."""

    def __init__(self) -> None:
        self._bars: list[tuple[float, float]] = []
        self._previous_close: float | None = None
        self.pattern_high: float | None = None
        self.pattern_low: float | None = None
        self.upper_target: float | None = None
        self.lower_target: float | None = None
        self.trade_taken = False

    def update(self, high: float, low: float, close: float) -> Shark32Decision:
        """Append one completed bar and return the source-equivalent decision."""
        if high < low or close > high or close < low:
            raise ValueError("bar prices are inconsistent")

        previous_pattern_high = self.pattern_high
        previous_pattern_low = self.pattern_low
        self._bars.append((high, low))
        if len(self._bars) > 3:
            self._bars.pop(0)

        pattern_detected = False
        if len(self._bars) == 3:
            first, second, current = self._bars
            pattern_detected = (
                first[1] < second[1] < current[1]
                and first[0] > second[0] > current[0]
            )
            if pattern_detected:
                self.pattern_high = first[0]
                self.pattern_low = first[1]
                pattern_range = self.pattern_high - self.pattern_low
                self.upper_target = self.pattern_high + pattern_range
                self.lower_target = self.pattern_low - pattern_range
                self.trade_taken = False

        entry_side = None
        if (
            not self.trade_taken
            and self.pattern_high is not None
            and previous_pattern_high is not None
            and self._previous_close is not None
            and close > self.pattern_high
            and self._previous_close <= previous_pattern_high
        ):
            entry_side = "BUY"
            self.trade_taken = True
        elif (
            not self.trade_taken
            and self.pattern_low is not None
            and previous_pattern_low is not None
            and self._previous_close is not None
            and close < self.pattern_low
            and self._previous_close >= previous_pattern_low
        ):
            entry_side = "SELL"
            self.trade_taken = True

        self._previous_close = close
        return Shark32Decision(
            pattern_detected=pattern_detected,
            entry_side=entry_side,
            pattern_high=self.pattern_high,
            pattern_low=self.pattern_low,
            upper_target=self.upper_target,
            lower_target=self.lower_target,
        )

    def reset(self) -> None:
        """Restore the model to its pre-data state."""
        self.__init__()


def build_exit_levels(
    side: str,
    close: float,
    upper_target: float | None,
    lower_target: float | None,
    long_stop_loss_pct: float,
    short_stop_loss_pct: float,
) -> ExitLevels | None:
    """Return the target and close-relative stop submitted after a completed bar."""
    if side == "LONG":
        if upper_target is None:
            return None
        return ExitLevels(
            limit_price=upper_target,
            stop_price=close * (1.0 - long_stop_loss_pct / 100.0),
        )
    if side == "SHORT":
        if lower_target is None:
            return None
        return ExitLevels(
            limit_price=lower_target,
            stop_price=close * (1.0 + short_stop_loss_pct / 100.0),
        )
    raise ValueError("side must be LONG or SHORT")


def exit_touched(side: str, levels: ExitLevels, high: float, low: float) -> bool:
    """Return whether a completed bar touched either active Pine exit level."""
    if side == "LONG":
        return high >= levels.limit_price or low <= levels.stop_price
    if side == "SHORT":
        return low <= levels.limit_price or high >= levels.stop_price
    raise ValueError("side must be LONG or SHORT")


STRATEGY_SLUG = "e9-shark-32-pattern-breakout"


class E9Shark32PatternBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 471691 configuration with the original signal defaults and managed sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_stop_loss_pct: PositiveFloat = 1.0
    short_stop_loss_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class E9Shark32PatternBreakoutStrategy(Strategy):
    """Trade close breakouts of locked Shark-32 levels with source exits.

    Managed runtime contract: one netting position. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot (the source
    fixed 1-unit quantity maps to ``order_fraction``). An opposite breakout closes
    the open position reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders, instead of the source
    double-quantity net reversal. When a completed bar touches the target or the
    close-relative stop, the exit latches: cancel open orders and keep closing
    reduce-only until actually flat with nothing pending; no entry on that path.
    The source stop is re-anchored to each close, so an added ``stop_loss_pct``
    loss exit measured from the actual average entry (``avg_px_open``) on
    completed bars bounds the loss from entry and routes into the same latch.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal and exit latch.
    """

    def __init__(self, config: E9Shark32PatternBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct, config.stop_loss_pct):
            if not 0.1 <= pct < 100.0:
                raise ValueError("stop loss percentages must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.model = Shark32Model()
        self._active_exit: ExitLevels | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        decision = self.model.update(high, low, close)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        position_side = self._position_side()
        if self._exit_pending:
            if self._latch_exit(position_side is not None):
                return
            position_side = None

        if position_side is not None and self._entry_stop_hit(high, low, position_side):
            self._active_exit = None
            self._latch_exit(True)
            return

        desired_side = None
        if decision.entry_side is not None:
            desired_side = "LONG" if decision.entry_side == "BUY" else "SHORT"

        if (
            position_side is not None
            and desired_side is not None
            and position_side != desired_side
            and not self._has_pending_orders()
        ):
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (decision.entry_side, close)
            self._active_exit = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if position_side is not None and self._active_exit is not None:
            if exit_touched(position_side, self._active_exit, high, low):
                self._active_exit = None
                self._latch_exit(True)
                return

        if position_side is not None:
            self._active_exit = build_exit_levels(
                position_side,
                close,
                decision.upper_target,
                decision.lower_target,
                float(self.config.long_stop_loss_pct),
                float(self.config.short_stop_loss_pct),
            )
        else:
            self._active_exit = None

        if (
            decision.entry_side is None
            or position_side is not None
            or self._has_pending_orders()
        ):
            return
        self._submit_entry(decision.entry_side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        signal_side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position_side() is not None or self._has_pending_orders():
            return
        if self.cache.positions_open(instrument_id=self.config.instrument_id):
            return
        self._submit_entry(signal_side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _entry_stop_hit(self, high: float, low: float, position_side: str) -> bool:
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
        if position_side == "LONG":
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal_side: str, price: float) -> None:
        """Submit one managed opening; reversals always open from flat."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if signal_side == "BUY" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float) -> Quantity | None:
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._active_exit = None
        self._exit_pending = False
        self._deferred_entry = None
