from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moving-average-crossover"


class SignalDirection(Enum):
    """Represent the direction selected from a completed source bar."""

    LONG = "long"
    SHORT = "short"


def signal_direction(
    fast_ema: float,
    medium_ema: float,
    slow_ema: float,
    previous_slow_ema: float,
) -> SignalDirection | None:
    """Return the source entry direction, or None when its filters disagree."""
    if fast_ema > medium_ema and slow_ema > previous_slow_ema:
        return SignalDirection.LONG
    if fast_ema < medium_ema and slow_ema < previous_slow_ema:
        return SignalDirection.SHORT
    return None


def should_exit(
    position_direction: SignalDirection,
    fast_ema: float,
    medium_ema: float,
    slow_ema: float,
    previous_slow_ema: float,
) -> bool:
    """Return whether the source conditions require closing a position."""
    if position_direction is SignalDirection.LONG:
        return fast_ema < medium_ema or slow_ema < previous_slow_ema
    return fast_ema > medium_ema or slow_ema > previous_slow_ema


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class MovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the three-EMA moving average strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 4
    medium_period: PositiveInt = 8
    slow_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.7e-05


class MovingAverageCrossover(Strategy):
    """Migrate the completed one-hour bar behavior of FMZ strategy 439870.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. Reversals close
    reduce-only first and open only after ``on_position_closed`` proves the
    account flat with nothing pending. An added ``stop_loss_pct`` stop from the
    actual average entry (not in the source), and a position without an average
    entry, cancel open orders and latch reduce-only closes until flat.
    """

    def __init__(self, config: MovingAverageCrossoverConfig) -> None:
        if not config.fast_period < config.medium_period < config.slow_period:
            raise ValueError("EMA periods must satisfy fast_period < medium_period < slow_period")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.medium_ema = ExponentialMovingAverage(config.medium_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.previous_slow_ema: float | None = None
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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        previous_slow_ema = self.previous_slow_ema
        self._update_indicators(close)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = 1 if is_long else -1 if is_short else 0
        stop_now = side != 0 and self._stop_triggered(side, bar)
        if stop_now or self._exit_pending:
            if self._latch_exit(side != 0) or stop_now:
                return
            is_long = is_short = False
        if not self._indicators_initialized() or previous_slow_ema is None:
            return

        direction = signal_direction(
            self.fast_ema.value,
            self.medium_ema.value,
            self.slow_ema.value,
            previous_slow_ema,
        )

        if direction is SignalDirection.LONG:
            self._enter_or_reverse(SignalDirection.LONG, is_long, is_short, close)
            return
        if direction is SignalDirection.SHORT:
            self._enter_or_reverse(SignalDirection.SHORT, is_short, is_long, close)
            return

        if is_long and should_exit(
            SignalDirection.LONG,
            self.fast_ema.value,
            self.medium_ema.value,
            self.slow_ema.value,
            previous_slow_ema,
        ):
            self._close_position()
        elif is_short and should_exit(
            SignalDirection.SHORT,
            self.fast_ema.value,
            self.medium_ema.value,
            self.slow_ema.value,
            previous_slow_ema,
        ):
            self._close_position()

    def _stop_triggered(self, side: int, bar: Bar) -> bool:
        """Return whether the added loss stop fired or the position has no average entry."""
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        return stop_loss_hit(
            side,
            bar.low.as_double(),
            bar.high.as_double(),
            average_entry,
            float(self.config.stop_loss_pct),
        )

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _update_indicators(self, close: float) -> None:
        """Update all EMAs and preserve the latest slow value for the next bar."""
        self.fast_ema.update_raw(close)
        self.medium_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.previous_slow_ema = self.slow_ema.value

    def _indicators_initialized(self) -> bool:
        return self.fast_ema.initialized and self.medium_ema.initialized and self.slow_ema.initialized

    def _enter_or_reverse(
        self,
        direction: SignalDirection,
        already_aligned: bool,
        opposite_position: bool,
        price: float,
    ) -> None:
        """Preserve no-pyramiding; reverse by closing first and opening once flat."""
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
        assert self.instrument is not None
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
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self.previous_slow_ema = None
        self._exit_pending = False
        self._deferred_entry = None
