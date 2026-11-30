from __future__ import annotations

from dataclasses import dataclass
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


STRATEGY_SLUG = "dual-atr-trailing-stop-strategy"


class PineRma:
    """Calculate Pine Script RMA with an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed_values: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return the initialized RMA when available."""
        if self.value is None:
            self.seed_values.append(value)
            if len(self.seed_values) < self.period:
                return None
            self.value = sum(self.seed_values) / self.period
            self.seed_values.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineAtr:
    """Reproduce Pine Script ATR from completed OHLC bars."""

    def __init__(self, period: int) -> None:
        self.rma = PineRma(period)
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one bar and return ATR after its warm-up completes."""
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return self.rma.update(true_range)


def update_trail(
    source: float,
    previous_source: float | None,
    atr: float,
    multiplier: float,
    previous_trail: float | None,
) -> float:
    """Return the next recursive trail using the source branch order."""
    prior = previous_trail if previous_trail is not None else 0.0
    stop_distance = atr * multiplier
    if previous_source is not None and source > prior and previous_source > prior:
        return max(prior, source - stop_distance)
    if previous_source is not None and source < prior and previous_source < prior:
        return min(prior, source + stop_distance)
    if source > prior:
        return source - stop_distance
    return source + stop_distance


@dataclass(frozen=True)
class TrailSignal:
    """Describe a completed bar signal and both current trail values."""

    side: str | None
    fast_trail: float | None
    slow_trail: float | None


class DualAtrSignalEngine:
    """Evaluate the two Pine ATR trails and their crossover signals."""

    def __init__(
        self,
        fast_atr_period: int,
        fast_atr_multiplier: float,
        slow_atr_period: int,
        slow_atr_multiplier: float,
    ) -> None:
        self.fast_atr = PineAtr(fast_atr_period)
        self.slow_atr = PineAtr(slow_atr_period)
        self.fast_atr_multiplier = fast_atr_multiplier
        self.slow_atr_multiplier = slow_atr_multiplier
        self.previous_source: float | None = None
        self.fast_trail: float | None = None
        self.slow_trail: float | None = None

    def update(self, high: float, low: float, close: float) -> TrailSignal:
        """Consume one completed bar and return a long, short, or empty signal."""
        fast_atr = self.fast_atr.update(high, low, close)
        slow_atr = self.slow_atr.update(high, low, close)
        previous_fast = self.fast_trail
        previous_slow = self.slow_trail
        if fast_atr is not None:
            self.fast_trail = update_trail(
                close,
                self.previous_source,
                fast_atr,
                self.fast_atr_multiplier,
                self.fast_trail,
            )
        if slow_atr is not None:
            self.slow_trail = update_trail(
                close,
                self.previous_source,
                slow_atr,
                self.slow_atr_multiplier,
                self.slow_trail,
            )
        self.previous_source = close

        side: str | None = None
        if (
            previous_fast is not None
            and previous_slow is not None
            and self.fast_trail is not None
            and self.slow_trail is not None
        ):
            if previous_fast <= previous_slow and self.fast_trail > self.slow_trail:
                side = "BUY"
            elif previous_fast >= previous_slow and self.fast_trail < self.slow_trail:
                side = "SELL"
        return TrailSignal(side, self.fast_trail, self.slow_trail)


class DualAtrTrailingStopStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the effective defaults of FMZ strategy 440561."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_atr_period: PositiveInt = 5
    fast_atr_multiplier: PositiveFloat = 0.5
    slow_atr_period: PositiveInt = 10
    slow_atr_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0084


class DualAtrTrailingStopStrategy(Strategy):
    """Hourly long-short strategy driven by crossovers of two recursive ATR trails.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-unit order maps to ``order_fraction``).
    An opposite signal closes the position reduce-only and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders; the legacy
    two-unit netting reversal is gone. The added ``stop_loss_pct`` loss exit closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualAtrTrailingStopStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source hourly timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_signal_engine(self) -> DualAtrSignalEngine:
        """Build fresh ATR and trail state from the configured source parameters."""
        return DualAtrSignalEngine(
            fast_atr_period=self.config.fast_atr_period,
            fast_atr_multiplier=self.config.fast_atr_multiplier,
            slow_atr_period=self.config.slow_atr_period,
            slow_atr_multiplier=self.config.slow_atr_multiplier,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal.side is None or self._has_pending_orders():
            return
        side = OrderSide.BUY if signal.side == "BUY" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _update_signal(self, bar: Bar) -> TrailSignal:
        """Update the source state machine from a completed bar using close as source."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _enter(self, order_side: OrderSide, price: float) -> None:
        """Submit one managed opening order from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
                reduce_only=False,
            ),
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
