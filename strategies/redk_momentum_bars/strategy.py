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


STRATEGY_SLUG = "redk-momentum-bars"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class RedkMomentumBarsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source three-minute momentum-bar signals."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 10
    slow_period: PositiveInt = 20
    delay_period: PositiveInt = 3
    filter_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00090078


class _SimpleMovingAverage:
    """Maintain the exact fixed-window average used by Pine SMA."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self._total = 0.0

    def update(self, value: float) -> float | None:
        """Append a value and return None until the window is complete."""
        if len(self._values) == self._period:
            self._total -= self._values[0]
        self._values.append(value)
        self._total += value
        if len(self._values) < self._period:
            return None
        return self._total / self._period

    def reset(self) -> None:
        self._values.clear()
        self._total = 0.0


class _WeightedMovingAverage:
    """Maintain a rolling WMA with the newest observation heaviest."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self._denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        """Append a value and return None until the window is complete."""
        self._values.append(value)
        if len(self._values) < self._period:
            return None
        weighted_sum = sum(index * item for index, item in enumerate(self._values, start=1))
        return weighted_sum / self._denominator

    def reset(self) -> None:
        self._values.clear()


class _MomentumSignal:
    """Replicate the source SMA momentum bars and zero-line cross alerts."""

    def __init__(self, config: RedkMomentumBarsStrategyConfig) -> None:
        self._fast = _SimpleMovingAverage(config.fast_period)
        self._slow = _SimpleMovingAverage(config.slow_period)
        self._filter = _SimpleMovingAverage(config.filter_period)
        self._relative_momentum = _WeightedMovingAverage(config.delay_period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None

    def update(self, close: float) -> int:
        """Return 1 for an upward cross, -1 for a downward cross, or 0."""
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        baseline = self._filter.update(close)
        if fast is None or slow is None or baseline is None:
            return 0

        relative_momentum = self._relative_momentum.update(slow - baseline)
        if relative_momentum is None:
            return 0

        fast_momentum = fast - baseline
        current_high = max(relative_momentum, fast_momentum)
        current_low = min(relative_momentum, fast_momentum)
        previous_high = self._previous_high
        previous_low = self._previous_low
        self._previous_high = current_high
        self._previous_low = current_low

        # Pine crossover and crossunder are false when the previous value is unavailable.
        if previous_high is None or previous_low is None:
            return 0
        if current_high > 0.0 and previous_high <= 0.0:
            return 1
        if current_low < 0.0 and previous_low >= 0.0:
            return -1
        return 0

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._filter.reset()
        self._relative_momentum.reset()
        self._previous_high = None
        self._previous_low = None


class RedkMomentumBarsStrategy(Strategy):
    """Trade source zero-line alerts and reverse the current net position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source fixed one-unit ``order_quantity`` maps to
    ``order_fraction`` at the benchmark-window median SOLUSDT close. An opposite alert
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RedkMomentumBarsStrategyConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _MomentumSignal(config)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if direction == 0 or self._has_pending():
            return

        desired_side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if (desired_side == OrderSide.BUY and is_long) or (desired_side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Pine strategy.entry reverses: close reduce-only first, open once actually flat.
            self._deferred_entry = (desired_side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(desired_side, close)

    def on_position_closed(self, event) -> None:
        """Complete a queued reversal only once flat with nothing pending."""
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

    def _advance(self, bar: Bar) -> int:
        return self._signal.update(bar.close.as_double())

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
        self._signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
