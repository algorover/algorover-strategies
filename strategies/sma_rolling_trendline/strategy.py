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


STRATEGY_SLUG = "sma-rolling-trendline"


def rolling_trendline(values: list[float]) -> float:
    """Return the Pine source's fitted value at its oldest window index."""
    count = len(values)
    if count < 2:
        raise ValueError("Rolling trendline requires at least two values")

    # Pine indexes the newest close as zero and evaluates the line at window - 1.
    newest_first = list(reversed(values))
    sum_x = count * (count - 1) / 2.0
    sum_y = sum(newest_first)
    sum_xy = sum(index * value for index, value in enumerate(newest_first))
    sum_x_squared = sum(index * index for index in range(count))
    denominator = count * sum_x_squared - sum_x * sum_x
    slope = (count * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / count
    return slope * (count - 1) + intercept


def source_signals(close: float, sma: float, trendline: float) -> tuple[bool, bool]:
    """Return the exact long-entry and long-exit comparisons from FMZ 440986."""
    enter_long = close > sma and close < trendline
    exit_long = close < sma and close > trendline
    return enter_long, exit_long


class SmaRollingTrendlineConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 440986."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 14
    trendline_window: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.7e-05


class SmaRollingTrendline(Strategy):
    """Run the source strategy's long-only SMA and rolling-trendline rules.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the former fixed 1-unit quantity is mapped to
    ``order_fraction`` at the benchmark-window median price. One long position, no entry
    while any position or order is live. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar's low breaches the percentage below the
    actual average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (fixed quantity mapped to a
    capital fraction), stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SmaRollingTrendlineConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.trendline_window < 2:
            raise ValueError("The trendline window must be at least two")

        history_size = max(int(config.sma_period), int(config.trendline_window))
        self.instrument: Instrument | None = None
        self.closes: deque[float] = deque(maxlen=history_size)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self.closes.append(close)
        signals = self._signals()
        in_position = self.portfolio.is_net_long(self.config.instrument_id) or (
            self.portfolio.is_net_short(self.config.instrument_id)
        )
        stop_hit = in_position and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending_orders():
            return

        enter_long, exit_long = signals
        position = self._open_position()
        if exit_long and position is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and position is None and not in_position:
            self._enter_long(close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        position = self._open_position()
        if position is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        # Scaled by 100 to avoid float misses exactly at the boundary.
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _signals(self) -> tuple[bool, bool] | None:
        """Calculate signals after both rolling windows have initialized."""
        sma_period = int(self.config.sma_period)
        trendline_window = int(self.config.trendline_window)
        if len(self.closes) < max(sma_period, trendline_window):
            return None

        values = list(self.closes)
        close = values[-1]
        sma = sum(values[-sma_period:]) / sma_period
        trendline = rolling_trendline(values[-trendline_window:])
        return source_signals(close, sma, trendline)

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        """Return whether an entry or exit order is still active."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> bool:
        """Submit the source strategy's long-only market entry at the managed size."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.closes.clear()
        self._exit_pending = False
