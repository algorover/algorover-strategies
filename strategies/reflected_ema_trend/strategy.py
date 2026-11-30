from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum
from math import isfinite, sqrt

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


STRATEGY_SLUG = "reflected-ema-trend"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class ReversalSignal(Enum):
    LONG = "long"
    SHORT = "short"


class WeightedMovingAverage:
    """Calculate a finite rolling weighted average with newest-value priority."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be at least one")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._weight_sum = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        if not isfinite(value):
            raise ValueError("value must be finite")
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        weighted_sum = sum(
            weight * item for weight, item in enumerate(self._values, start=1)
        )
        return weighted_sum / self._weight_sum


class HullMovingAverage:
    """Calculate HMA as WMA(2 * WMA(n / 2) - WMA(n), sqrt(n))."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be at least one")
        self._half = WeightedMovingAverage(max(1, period // 2))
        self._full = WeightedMovingAverage(period)
        self._root = WeightedMovingAverage(max(1, int(sqrt(period) + 0.5)))

    def update(self, value: float) -> float | None:
        half = self._half.update(value)
        full = self._full.update(value)
        if half is None or full is None:
            return None
        return self._root.update(2.0 * half - full)


class ReflectedEmaTrendSignal:
    """Port the source reflected-HMA threshold and reversal state machine."""

    def __init__(
        self,
        short_hma_period: int,
        long_hma_period: int,
        smoothing_period: int,
        correction_percent: float,
    ) -> None:
        if short_hma_period >= long_hma_period:
            raise ValueError("short_hma_period must be less than long_hma_period")
        if not 0.0 <= correction_percent <= 100.0:
            raise ValueError("correction_percent must be between zero and 100")
        self._short_hma = HullMovingAverage(short_hma_period)
        self._long_hma = HullMovingAverage(long_hma_period)
        self._smoothed_reflection = HullMovingAverage(smoothing_period)
        self._correction_rate = correction_percent * 0.01
        self.direction = 0
        self.peak: float | None = None
        self.trough: float | None = None
        self.trend_limit: float | None = None

    def update(self, close: float) -> ReversalSignal | None:
        short_hma = self._short_hma.update(close)
        long_hma = self._long_hma.update(close)
        if short_hma is None or long_hma is None:
            return None

        # The source conditional simplifies to the same reflection in both branches.
        reflected = 2.0 * short_hma - long_hma
        smoothed = self._smoothed_reflection.update(reflected)
        if smoothed is None:
            return None
        return self.update_smoothed(smoothed)

    def update_smoothed(self, smoothed: float) -> ReversalSignal | None:
        """Advance the source state machine from an already smoothed value."""
        if not isfinite(smoothed):
            raise ValueError("smoothed value must be finite")
        if self.peak is None:
            self.peak = smoothed
        if self.trough is None:
            self.trough = smoothed

        if self.direction >= 0:
            self.peak = max(self.peak, smoothed)
            self.trend_limit = self.peak * (1.0 - self._correction_rate)
            if smoothed <= self.trend_limit:
                self.direction = -1
                self.trough = smoothed
                return ReversalSignal.SHORT
            return None

        self.trough = min(self.trough, smoothed)
        self.trend_limit = self.trough * (1.0 + self._correction_rate)
        if smoothed >= self.trend_limit:
            self.direction = 1
            self.peak = smoothed
            return ReversalSignal.LONG
        return None


class ReflectedEmaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_hma_period: PositiveInt = 36
    long_hma_period: PositiveInt = 44
    smoothing_period: PositiveInt = 2
    correction_percent: float = 0.04
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class ReflectedEmaTrend(Strategy):
    """Reverse positions using the reflected Hull moving-average trend limit.

    This ports the executable behavior of FMZ strategy 473397. The strategy
    starts neutral, enters short after the first threshold drawdown, and then
    reverses between short and long. The source defines no protective stop or
    take-profit orders. Its additional HMA crossover values are plotting-only
    and therefore do not affect entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source fixed one-unit ``order_quantity`` maps to
    ``order_fraction`` at the benchmark-window median BTCUSDT close. A reversal closes
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: ReflectedEmaTrendConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = ReflectedEmaTrendSignal(
            short_hma_period=int(config.short_hma_period),
            long_hma_period=int(config.long_hma_period),
            smoothing_period=int(config.smoothing_period),
            correction_percent=float(config.correction_percent),
        )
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
            self._advance(data)

    def _advance(self, bar: Bar) -> ReversalSignal | None:
        return self._signals.update(bar.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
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
            is_long = is_short = in_position = False
        if signal is None or self._has_pending_orders():
            return
        if signal is ReversalSignal.LONG:
            if is_long:
                return
            side = OrderSide.BUY
        else:
            if is_short:
                return
            side = OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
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
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending_orders(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
