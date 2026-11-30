from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-moving-average-crossover"


@dataclass(frozen=True)
class SourceSignals:
    """Signals calculated from one completed source bar."""

    enter_long: bool
    enter_short: bool
    bull_exit: bool
    bear_exit: bool
    bull_reenter: bool
    bear_reenter: bool


@dataclass(frozen=True)
class SourceState:
    """Mirror the two persistent position flags used by the Pine source."""

    long_open: bool = False
    short_open: bool = False


@dataclass(frozen=True)
class SourceActions:
    """Return structure for orders emitted after the Pine state mutations."""

    enter_long: bool
    reenter_long: bool
    exit_long: bool
    enter_short: bool
    reenter_short: bool
    exit_short: bool


def crossed_over(current_a: float, current_b: float, previous_a: float, previous_b: float) -> bool:
    """Return Pine-compatible crossover behavior for completed bars."""
    return current_a > current_b and previous_a <= previous_b


def crossed_under(current_a: float, current_b: float, previous_a: float, previous_b: float) -> bool:
    """Return Pine-compatible crossunder behavior for completed bars."""
    return current_a < current_b and previous_a >= previous_b


def calculate_source_signals(
    *,
    high: float,
    low: float,
    fast_ema: float,
    fast_exit_ema: float,
    slow_high_ema: float,
    slow_low_ema: float,
    previous_fast_ema: float,
    previous_fast_exit_ema: float,
    previous_slow_high_ema: float,
    previous_slow_low_ema: float,
    previous_bull_exit: bool,
    bull_exit_two_bars_ago: bool,
    previous_bear_exit: bool,
    exit_tuner: float,
) -> SourceSignals:
    """Calculate the source signals, including its asymmetric short-exit references."""
    enter_long = crossed_over(
        fast_ema,
        slow_high_ema,
        previous_fast_ema,
        previous_slow_high_ema,
    )
    enter_short = crossed_under(
        fast_ema,
        slow_low_ema,
        previous_fast_ema,
        previous_slow_low_ema,
    )
    exit_long_cross = crossed_under(
        fast_exit_ema,
        slow_high_ema,
        previous_fast_exit_ema,
        previous_slow_high_ema,
    )
    # The Pine source also compares the short exit against the high-price EMA.
    exit_short_cross = crossed_over(
        fast_exit_ema,
        slow_high_ema,
        previous_fast_exit_ema,
        previous_slow_high_ema,
    )

    bull = fast_ema > slow_high_ema
    bear = fast_ema < slow_low_ema
    bull_exit = (
        (bull and low > fast_exit_ema * (1.0 + exit_tuner))
        or exit_long_cross
        or (not bear and fast_exit_ema > high)
    )
    bear_exit = (
        (bear and fast_exit_ema * (1.0 - exit_tuner) > high)
        or exit_short_cross
        or (not bull and low > fast_exit_ema)
    )
    bull_reenter = bull and previous_bull_exit and low <= fast_exit_ema and not enter_long
    bear_reenter = (
        bear
        and (previous_bear_exit or (bull_exit_two_bars_ago and previous_bull_exit))
        and fast_exit_ema <= high
        and not enter_short
    )
    return SourceSignals(
        enter_long=enter_long,
        enter_short=enter_short,
        bull_exit=bull_exit,
        bear_exit=bear_exit,
        bull_reenter=bull_reenter,
        bear_reenter=bear_reenter,
    )


def advance_source_state(state: SourceState, signals: SourceSignals) -> tuple[SourceState, SourceActions]:
    """Apply Pine statements in order and return the resulting state and order gates."""
    long_open = state.long_open
    short_open = state.short_open

    if signals.enter_long and not signals.bull_exit and not long_open:
        long_open = True
        if short_open:
            short_open = False
    if signals.bull_reenter and not long_open:
        long_open = True
    if signals.bull_exit and long_open:
        long_open = False
    if signals.enter_short and not signals.bear_exit and not short_open:
        short_open = True
        if long_open:
            long_open = False
    # Preserve the source assignment: bearish re-entry sets the long flag.
    if signals.bear_reenter and not short_open:
        long_open = True
    if signals.bear_exit and short_open:
        short_open = False

    next_state = SourceState(long_open=long_open, short_open=short_open)
    actions = SourceActions(
        enter_long=signals.enter_long,
        reenter_long=signals.bull_reenter and not long_open,
        exit_long=signals.bull_exit and long_open,
        enter_short=signals.enter_short,
        reenter_short=signals.bear_reenter and not short_open,
        exit_short=signals.bear_exit and short_open,
    )
    return next_state, actions


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class MomentumMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ momentum moving-average crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 3
    slow_period: PositiveInt = 15
    fast_exit_period: PositiveInt = 3
    exit_tuner: PositiveFloat = 0.005
    reentry_size_multiplier: PositiveFloat = 0.25
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 20000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.46


class MomentumMovingAverageCrossover(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 427526.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed four-unit entry and
    ``reentry_size_multiplier`` keeps the source one-to-four re-entry size ratio.
    An opposite entry closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with nothing pending. An added
    ``stop_loss_pct`` stop from the actual average entry (or a position without
    an average entry) cancels open orders and latches reduce-only closes.
    """

    def __init__(self, config: MomentumMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.reentry_size_multiplier > 1.0:
            raise ValueError("reentry_size_multiplier must be <= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.fast_exit_ema = ExponentialMovingAverage(config.fast_exit_period)
        self.slow_high_ema = ExponentialMovingAverage(config.slow_period)
        self.slow_low_ema = ExponentialMovingAverage(config.slow_period)
        self.source_state = SourceState()
        self.previous_fast_ema: float | None = None
        self.previous_fast_exit_ema: float | None = None
        self.previous_slow_high_ema: float | None = None
        self.previous_slow_low_ema: float | None = None
        self.previous_bull_exit = False
        self.bull_exit_two_bars_ago = False
        self.previous_bear_exit = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            signals = self._update_and_calculate(data)
            if signals is not None:
                self._remember_exit_signals(signals)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._position_side()
        exit_now = False
        if side != 0 and not self._exit_pending:
            average_entry = self._average_entry()
            exit_now = average_entry is None or stop_loss_hit(
                side,
                bar.low.as_double(),
                bar.high.as_double(),
                average_entry,
                float(self.config.stop_loss_pct),
            )

        signals = self._update_and_calculate(bar)
        actions = None
        if signals is not None:
            self.source_state, actions = advance_source_state(self.source_state, signals)
            self._remember_exit_signals(signals)
        if exit_now or self._exit_pending:
            if self._latch_exit(side != 0) or exit_now:
                return
        if actions is None:
            return

        close = bar.close.as_double()
        reentry = float(self.config.reentry_size_multiplier)
        if actions.enter_long:
            self._submit_entry(OrderSide.BUY, 1.0, close)
        if actions.reenter_long:
            self._submit_entry(OrderSide.BUY, reentry, close)
        if actions.exit_long:
            self._close_position()
        if actions.enter_short:
            self._submit_entry(OrderSide.SELL, 1.0, close)
        if actions.reenter_short:
            self._submit_entry(OrderSide.SELL, reentry, close)
        if actions.exit_short:
            self._close_position()

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, multiplier, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position_side() != 0 or self._has_pending_orders():
            return
        self._open(side, multiplier, price)

    def _update_and_calculate(self, bar: Bar) -> SourceSignals | None:
        """Update all source EMAs and return signals when prior values are available."""
        previous_fast_ema = self.previous_fast_ema
        previous_fast_exit_ema = self.previous_fast_exit_ema
        previous_slow_high_ema = self.previous_slow_high_ema
        previous_slow_low_ema = self.previous_slow_low_ema

        self.fast_ema.update_raw(bar.close.as_double())
        self.fast_exit_ema.update_raw(bar.close.as_double())
        self.slow_high_ema.update_raw(bar.high.as_double())
        self.slow_low_ema.update_raw(bar.low.as_double())

        self.previous_fast_ema = self.fast_ema.value
        self.previous_fast_exit_ema = self.fast_exit_ema.value
        self.previous_slow_high_ema = self.slow_high_ema.value
        self.previous_slow_low_ema = self.slow_low_ema.value

        if (
            previous_fast_ema is None
            or previous_fast_exit_ema is None
            or previous_slow_high_ema is None
            or previous_slow_low_ema is None
            or not self._indicators_initialized()
        ):
            return None
        return calculate_source_signals(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            fast_ema=self.fast_ema.value,
            fast_exit_ema=self.fast_exit_ema.value,
            slow_high_ema=self.slow_high_ema.value,
            slow_low_ema=self.slow_low_ema.value,
            previous_fast_ema=previous_fast_ema,
            previous_fast_exit_ema=previous_fast_exit_ema,
            previous_slow_high_ema=previous_slow_high_ema,
            previous_slow_low_ema=previous_slow_low_ema,
            previous_bull_exit=self.previous_bull_exit,
            bull_exit_two_bars_ago=self.bull_exit_two_bars_ago,
            previous_bear_exit=self.previous_bear_exit,
            exit_tuner=self.config.exit_tuner,
        )

    def _indicators_initialized(self) -> bool:
        return (
            self.fast_ema.initialized
            and self.fast_exit_ema.initialized
            and self.slow_high_ema.initialized
            and self.slow_low_ema.initialized
        )

    def _remember_exit_signals(self, signals: SourceSignals) -> None:
        """Shift the source exit history required by one- and two-bar references."""
        self.bull_exit_two_bars_ago = self.previous_bull_exit
        self.previous_bull_exit = signals.bull_exit
        self.previous_bear_exit = signals.bear_exit

    def _submit_entry(self, side: OrderSide, multiplier: float, price: float) -> None:
        """Submit a source entry while preserving zero-pyramiding behavior."""
        assert self.instrument is not None
        is_aligned = (
            side == OrderSide.BUY and self.portfolio.is_net_long(self.config.instrument_id)
        ) or (
            side == OrderSide.SELL and self.portfolio.is_net_short(self.config.instrument_id)
        )
        if is_aligned or self._has_pending_orders():
            return
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            # Close the opposite position first; open only once actually flat.
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (side, multiplier, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, multiplier, price)

    def _open(self, side: OrderSide, multiplier: float, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _close_position(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _qty(self, price: float, multiplier: float = 1.0):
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
                strategy_size_multiplier=multiplier,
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

    def on_stop(self) -> None:
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.fast_exit_ema.reset()
        self.slow_high_ema.reset()
        self.slow_low_ema.reset()
        self.source_state = SourceState()
        self.previous_fast_ema = None
        self.previous_fast_exit_ema = None
        self.previous_slow_high_ema = None
        self.previous_slow_low_ema = None
        self.previous_bull_exit = False
        self.bull_exit_two_bars_ago = False
        self.previous_bear_exit = False
        self._exit_pending = False
        self._deferred_entry = None
