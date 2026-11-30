from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "dual-exponential-smoothing-trend-following"


class FiniteExponentialSmoother:
    """Calculate the source's normalized finite exponential weighted average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._prices: deque[float] = deque(maxlen=period)
        alpha = 2.0 / (period + 1.0)
        self._weights = tuple((1.0 - alpha) ** index for index in range(period))
        self._weight_sum = sum(self._weights)

    def update(self, price: float) -> float | None:
        self._prices.appendleft(price)
        if len(self._prices) < self.period:
            return None
        return sum(value * weight for value, weight in zip(self._prices, self._weights)) / self._weight_sum


def crossover_direction(
    current_fast: float,
    current_slow: float,
    previous_fast: float | None,
    previous_slow: float | None,
) -> int:
    """Return 1 for an upward cross, -1 for a downward cross, or 0 otherwise."""
    if previous_fast is None or previous_slow is None:
        return 0
    if current_fast > current_slow and previous_fast <= previous_slow:
        return 1
    if current_fast < current_slow and previous_fast >= previous_slow:
        return -1
    return 0


def exit_levels(close: float, direction: int, profit_points: float, loss_points: float) -> tuple[float, float]:
    """Return the fixed target and stop created from the signal bar close."""
    if direction == 1:
        return close + profit_points, close - loss_points
    if direction == -1:
        return close - profit_points, close + loss_points
    raise ValueError("direction must be 1 or -1")


def exit_was_touched(
    low: float,
    high: float,
    direction: int,
    profit_target: float | None,
    stop_loss: float | None,
) -> bool:
    """Return whether a completed bar touched either active fixed-price exit."""
    if profit_target is None or stop_loss is None:
        return False
    if direction == 1:
        return low <= stop_loss or high >= profit_target
    if direction == -1:
        return high >= stop_loss or low <= profit_target
    return False


class DualExponentialSmoothingTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    primary_window: PositiveInt = 9
    secondary_window: PositiveInt = 30
    enable_risk_parameters: bool = True
    profit_target_points: PositiveFloat = 30.0
    stop_loss_points: PositiveFloat = 30.0
    warmup_days: PositiveInt = 31
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualExponentialSmoothingTrendFollowing(Strategy):
    """Finite exponential smoothing crossover with fixed-point risk exits.

    This completed-bar port preserves FMZ strategy 481355. It transforms each
    bar to (high + low + 2 * close) / 4, reverses on fast/slow crossings, sizes the
    source's 200 percent of equity as leverage 2 x order_fraction 1.0, and keeps target and stop prices
    fixed from the signal bar close until the position closes or reverses.

    Strategy Refactor V3 (2026-09-25): every opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current equity, gross
    position and reserved opening orders). An opposite stance closes the open position reduce-only first; the new side opens only in
    ``on_position_closed`` once the account is flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. The fixed-point target/stop exits share the same latch.
    """

    def __init__(self, config: DualExponentialSmoothingTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.primary_window < 2:
            raise ValueError("primary_window must be at least 2")
        if config.secondary_window < 5:
            raise ValueError("secondary_window must be at least 5")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = FiniteExponentialSmoother(int(config.primary_window))
        self._slow = FiniteExponentialSmoother(int(config.secondary_window))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._profit_target: float | None = None
        self._stop_loss: float | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        direction = 1 if is_long else -1 if is_short else 0
        if bool(self.config.enable_risk_parameters) and exit_was_touched(
            bar.low.as_double(),
            bar.high.as_double(),
            direction,
            self._profit_target,
            self._stop_loss,
        ):
            # Fixed-point target/stop exits share the persistent reduce-only exit latch.
            self._exit_pending = True
            self._clear_exits()

        signal = self._update_signal(bar)
        if self._risk_exit_active(bar) or signal == 0 or self._has_pending():
            return
        close = bar.close.as_double()
        if signal == 1 and not is_long:
            self._set_exits(close, 1)
            self._rebalance(1, close)
        elif signal == -1 and not is_short:
            self._set_exits(close, -1)
            self._rebalance(-1, close)

    def _update_signal(self, bar: Bar) -> int:
        modified_close = (
            bar.high.as_double() + bar.low.as_double() + 2.0 * bar.close.as_double()
        ) / 4.0
        current_fast = self._fast.update(modified_close)
        current_slow = self._slow.update(modified_close)
        if current_fast is None or current_slow is None:
            return 0
        direction = crossover_direction(
            current_fast,
            current_slow,
            self._previous_fast,
            self._previous_slow,
        )
        self._previous_fast = current_fast
        self._previous_slow = current_slow
        return direction

    def _set_exits(self, close: float, direction: int) -> None:
        self._profit_target, self._stop_loss = exit_levels(
            close,
            direction,
            float(self.config.profit_target_points),
            float(self.config.stop_loss_points),
        )

    def _clear_exits(self) -> None:
        self._profit_target = None
        self._stop_loss = None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assumes flat."""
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

    def _rebalance(self, desired: int, close: float) -> None:
        """Target stance: 0 flattens; an opposite side closes first and opens on close."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Apply the loss exit and the persistent exit latch; True while exiting."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if not self._exit_pending:
            return False
        return self._latch_exit(in_position)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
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
        """Completed-bar loss check against the actual average fill (scaled by 100)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it unprotected.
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

    def on_position_closed(self, event) -> None:
        """Open a deferred flip only once actually flat with no pending orders."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._fast = FiniteExponentialSmoother(int(self.config.primary_window))
        self._slow = FiniteExponentialSmoother(int(self.config.secondary_window))
        self._previous_fast = None
        self._previous_slow = None
        self._clear_exits()
