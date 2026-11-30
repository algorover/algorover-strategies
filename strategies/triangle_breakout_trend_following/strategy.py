from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Iterable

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


STRATEGY_SLUG = "triangle-breakout-trend-following"
MAX_ENTRIES = 2  # source Pine pyramiding limit


def is_triangle_point(previous_closes: Iterable[float], low: float, high: float) -> bool:
    """Return the literal Pine range test against prior completed closes."""
    closes = tuple(previous_closes)
    if not closes:
        return False
    return low > min(closes) and high < max(closes)


def crossed_under(
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
) -> bool:
    """Return Pine-compatible crossunder state for two completed-bar values."""
    return (
        previous_fast is not None
        and previous_slow is not None
        and fast < slow
        and previous_fast >= previous_slow
    )


def stop_price(average_entry_price: float, stop_loss_percent: float) -> float:
    """Return the close-based stop threshold used by the source strategy."""
    return average_entry_price * (1.0 - stop_loss_percent * 0.01)


class TriangleBreakoutTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ triangle-point trend-following strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    num_periods: PositiveInt = 9
    fast_ema_period: PositiveInt = 13
    slow_ema_period: PositiveInt = 65
    trend_ema_period: PositiveInt = 200
    stop_loss_percent: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.055817
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.134


class TriangleBreakoutTrendFollowing(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 427367.

    Managed runtime (Strategy Refactor V3): each long leg (source limit two) is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy fixed 3 ETH) against
    the Runtime exposure snapshot, so the filled first leg counts against the cap of
    the second. The EMA crossunder exit and the close-based stop below the actual
    average fill cancel orders and close reduce-only through a persistent latch until
    flat with nothing pending. After a restart the leg count is unknown, so no
    further legs are added to the open position; a long without a usable average
    price is latch-closed.
    """

    def __init__(self, config: TriangleBreakoutTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_ENTRIES > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * 2 entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.trend_ema = ExponentialMovingAverage(config.trend_ema_period)
        self.previous_closes: deque[float] = deque(maxlen=config.num_periods)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.entry_count = 0
        self._exit_pending = False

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

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        triangle_point = (
            len(self.previous_closes) == self.config.num_periods
            and is_triangle_point(self.previous_closes, low, high)
        )
        prior_fast = self.previous_fast
        prior_slow = self.previous_slow
        self._update_indicators(close)

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending:
            self._latch_exit(not self.portfolio.is_flat(instrument_id))
            if self._exit_pending:
                return
            is_long = False

        if is_long:
            average_entry = self._average_entry_price()
            if average_entry is None or average_entry <= 0.0:
                self._latch_exit(True)  # unknown entry price: fail closed
                return
            if self.entry_count == 0:
                self.entry_count = MAX_ENTRIES  # restart: leg count unknown, no adds

        if not (self.fast_ema.initialized and self.slow_ema.initialized and self.trend_ema.initialized):
            return

        if not is_long:
            if not self._has_pending_orders():
                self.entry_count = 0
            if triangle_point and self.fast_ema.value > self.trend_ema.value:
                self._submit_entry(close)
            return

        if crossed_under(prior_fast, prior_slow, self.fast_ema.value, self.slow_ema.value):
            self._latch_exit(True)
            return
        if close * 100.0 < average_entry * (100.0 - float(self.config.stop_loss_percent)):
            self._latch_exit(True)
            return

        long_condition = triangle_point and self.fast_ema.value > self.trend_ema.value
        if (
            long_condition
            and close < average_entry
            and self.entry_count < MAX_ENTRIES
        ):
            self._submit_entry(close)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _update_indicators(self, close: float) -> None:
        """Advance all EMA states and the prior-close window exactly once."""
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.trend_ema.update_raw(close)
        self.previous_fast = self.fast_ema.value
        self.previous_slow = self.slow_ema.value
        self.previous_closes.append(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        """Return the open net position average, or None when no position is cached."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _submit_entry(self, price: float) -> None:
        """Submit one managed long leg while respecting Pine pyramiding."""
        if self.instrument is None or self._has_pending_orders() or self.entry_count >= MAX_ENTRIES:
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size one leg from the Runtime snapshot; the filled leg and reservations count."""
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

    def on_order_filled(self, event) -> None:
        """Count filled long legs so the two-entry Pine limit is preserved."""
        if event.order_side == OrderSide.BUY:
            self.entry_count = min(MAX_ENTRIES, self.entry_count + 1)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.trend_ema.reset()
        self.previous_closes.clear()
        self.previous_fast = None
        self.previous_slow = None
        self.entry_count = 0
        self._exit_pending = False
