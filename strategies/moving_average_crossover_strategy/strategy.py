from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moving-average-crossover-strategy"


class SignalDirection(Enum):
    """Represent a crossover direction from a completed bar."""

    LONG = "long"
    SHORT = "short"


def crossover_direction(
    previous_fast: float,
    fast: float,
    previous_slow: float,
    slow: float,
) -> SignalDirection | None:
    """Return the Pine crossover direction for the current completed bar."""
    if fast > slow and previous_fast <= previous_slow:
        return SignalDirection.LONG
    if slow > fast and previous_slow <= previous_fast:
        return SignalDirection.SHORT
    return None


def protection_levels(
    entry_price: float,
    direction: SignalDirection,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float | None, float | None]:
    """Return take-profit and stop levels, using zero to disable either level."""
    take_profit = None
    stop_loss = None
    if direction is SignalDirection.LONG:
        if take_profit_pct > 0:
            take_profit = entry_price * (1 + take_profit_pct / 100)
        if stop_loss_pct > 0:
            stop_loss = entry_price * (1 - stop_loss_pct / 100)
    else:
        if take_profit_pct > 0:
            take_profit = entry_price * (1 - take_profit_pct / 100)
        if stop_loss_pct > 0:
            stop_loss = entry_price * (1 + stop_loss_pct / 100)
    return take_profit, stop_loss


def protection_hit(
    direction: SignalDirection,
    bar_high: float,
    bar_low: float,
    take_profit: float | None,
    stop_loss: float | None,
) -> bool:
    """Return whether a completed bar touched either active protection level."""
    if direction is SignalDirection.LONG:
        return (take_profit is not None and bar_high >= take_profit) or (
            stop_loss is not None and bar_low <= stop_loss
        )
    return (take_profit is not None and bar_low <= take_profit) or (
        stop_loss is not None and bar_high >= stop_loss
    )


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class MovingAverageCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the two-SMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 50
    slow_period: PositiveInt = 200
    long_take_profit_pct: float = 0.0
    long_stop_loss_pct: PositiveFloat = 10.0
    short_take_profit_pct: float = 0.0
    short_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.074


class MovingAverageCrossoverStrategy(Strategy):
    """Migrate the completed three-minute bar behavior of FMZ strategy 428856.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. Reversals close
    reduce-only first and open only after ``on_position_closed`` proves the
    account flat with nothing pending. The source stop percentages can no
    longer be disabled (positive, preset 10%) and are measured from the actual
    average entry; stop, take-profit, or a position without an average entry
    cancel open orders and latch reduce-only closes until flat.
    """

    def __init__(self, config: MovingAverageCrossoverStrategyConfig) -> None:
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        percentages = (
            config.long_take_profit_pct,
            config.long_stop_loss_pct,
            config.short_take_profit_pct,
            config.short_stop_loss_pct,
        )
        if any(value < 0 for value in percentages):
            raise ValueError("Protection percentages must be non-negative")
        for stop in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= stop < 100.0:
                raise ValueError("stop-loss percentages must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=config.slow_period)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[SignalDirection, float] | None = None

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
            self._update_averages(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        prior_fast = self._previous_fast
        prior_slow = self._previous_slow
        current = self._update_averages(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        exit_now = (is_long and self._protection_was_hit(bar, SignalDirection.LONG)) or (
            is_short and self._protection_was_hit(bar, SignalDirection.SHORT)
        )
        if exit_now or self._exit_pending:
            if self._latch_exit(is_long or is_short) or exit_now:
                return
            is_long = is_short = False
        if current is None or prior_fast is None or prior_slow is None:
            return

        fast, slow = current
        direction = crossover_direction(prior_fast, fast, prior_slow, slow)
        if direction is SignalDirection.LONG:
            self._enter_or_reverse(direction, is_long, is_short, close)
        elif direction is SignalDirection.SHORT:
            self._enter_or_reverse(direction, is_short, is_long, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._submit_entry(direction, price)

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

    def _update_averages(self, close: float) -> tuple[float, float] | None:
        """Update rolling SMAs and retain values for exact crossover detection."""
        self._closes.append(close)
        if len(self._closes) < self.config.slow_period:
            return None
        values = tuple(self._closes)
        fast = sum(values[-self.config.fast_period :]) / self.config.fast_period
        slow = sum(values) / self.config.slow_period
        self._previous_fast = fast
        self._previous_slow = slow
        return fast, slow

    def _protection_was_hit(self, bar: Bar, direction: SignalDirection) -> bool:
        """Evaluate percentage levels from the actual average entry on the completed bar.

        A position without a strategy position record or average entry is closed
        rather than held without its stop.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return True
        entry_price = float(positions[0].avg_px_open)
        if entry_price <= 0.0:
            return True
        if direction is SignalDirection.LONG:
            take_profit_pct = self.config.long_take_profit_pct
            stop_loss_pct = self.config.long_stop_loss_pct
        else:
            take_profit_pct = self.config.short_take_profit_pct
            stop_loss_pct = self.config.short_stop_loss_pct
        side = 1 if direction is SignalDirection.LONG else -1
        if stop_loss_hit(side, bar.low.as_double(), bar.high.as_double(), entry_price, stop_loss_pct):
            return True
        take_profit, _ = protection_levels(entry_price, direction, take_profit_pct, 0.0)
        return protection_hit(
            direction,
            bar.high.as_double(),
            bar.low.as_double(),
            take_profit,
            None,
        )

    def _enter_or_reverse(
        self,
        direction: SignalDirection,
        already_aligned: bool,
        opposite_position: bool,
        price: float,
    ) -> None:
        """Keep no-pyramiding; reverse by closing first and opening once flat."""
        if already_aligned:
            return
        if opposite_position:
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (direction, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry(direction, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: SignalDirection, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
            quantity=quantity,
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
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
