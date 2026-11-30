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


STRATEGY_SLUG = "dual-moving-average-crossover-reversal"

class SignalDirection(Enum):
    """Represent a confirmed crossover direction."""

    LONG = "long"
    SHORT = "short"


class RollingSimpleMovingAverage:
    """Maintain a fixed-period simple moving average from completed closes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("Simple moving average is not initialized")
        return self._sum / self.period

    def update(self, close: float) -> None:
        self._values.append(close)
        self._sum += close
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


def crossover_signal(
    previous_fast: float,
    previous_medium: float,
    fast: float,
    medium: float,
    slow: float,
    close: float,
) -> SignalDirection | None:
    """Return the FMZ crossover signal after applying its slow-SMA filter."""
    if previous_fast <= previous_medium and fast > medium and close > slow:
        return SignalDirection.LONG
    if previous_fast >= previous_medium and fast < medium and close < slow:
        return SignalDirection.SHORT
    return None


def holding_period_expired(bars_since_entry: int | None, maximum_bars: int = 5) -> bool:
    """Return whether the source's five-bar position timer has elapsed."""
    return bars_since_entry is not None and bars_since_entry >= maximum_bars


class DualMovingAverageCrossoverReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the filtered dual-SMA reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 9
    medium_period: PositiveInt = 14
    slow_period: PositiveInt = 50
    holding_bars: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00224


class DualMovingAverageCrossoverReversal(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 433950.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite crossover closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMovingAverageCrossoverReversalConfig) -> None:
        if not config.fast_period < config.medium_period < config.slow_period:
            raise ValueError("SMA periods must satisfy fast_period < medium_period < slow_period")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_sma = RollingSimpleMovingAverage(config.fast_period)
        self.medium_sma = RollingSimpleMovingAverage(config.medium_period)
        self.slow_sma = RollingSimpleMovingAverage(config.slow_period)
        self.previous_fast: float | None = None
        self.previous_medium: float | None = None
        self.bars_since_entry: int | None = None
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
        previous_fast = self.previous_fast
        previous_medium = self.previous_medium
        self._update_averages(close)
        signal = None
        if self._averages_initialized() and previous_fast is not None and previous_medium is not None:
            signal = crossover_signal(
                previous_fast,
                previous_medium,
                self.fast_sma.value,
                self.medium_sma.value,
                self.slow_sma.value,
                close,
            )

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self.bars_since_entry = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signal is not None:
            self._enter_or_reverse(signal, close, is_long=is_long, is_short=is_short)
            self.bars_since_entry = 0
            return

        if self.bars_since_entry is None:
            return
        self.bars_since_entry += 1
        if holding_period_expired(self.bars_since_entry, self.config.holding_bars):
            self._close_position()
            self.bars_since_entry = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(direction, price)

    def _update_averages(self, close: float) -> None:
        """Update all averages while retaining the last complete fast pair."""
        self.fast_sma.update(close)
        self.medium_sma.update(close)
        self.slow_sma.update(close)
        if self.fast_sma.initialized and self.medium_sma.initialized:
            self.previous_fast = self.fast_sma.value
            self.previous_medium = self.medium_sma.value

    def _averages_initialized(self) -> bool:
        return self.fast_sma.initialized and self.medium_sma.initialized and self.slow_sma.initialized

    def _enter_or_reverse(
        self,
        direction: SignalDirection,
        close: float,
        *,
        is_long: bool,
        is_short: bool,
    ) -> None:
        """Retain Pine's no-pyramiding entry; reverse by closing first, opening when flat."""
        already_aligned = is_long if direction is SignalDirection.LONG else is_short
        opposite_position = is_short if direction is SignalDirection.LONG else is_long
        if already_aligned:
            return
        if opposite_position:
            self._deferred_entry = (direction, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry(direction, close)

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: SignalDirection, price: float) -> None:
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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_sma.reset()
        self.medium_sma.reset()
        self.slow_sma.reset()
        self.previous_fast = None
        self.previous_medium = None
        self.bars_since_entry = None
        self._exit_pending = False
        self._deferred_entry = None
