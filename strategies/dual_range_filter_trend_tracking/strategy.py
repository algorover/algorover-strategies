from __future__ import annotations

from datetime import timedelta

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


STRATEGY_SLUG = "dual-range-filter-trend-tracking"


class DualRangeFilterTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_quantity: PositiveFloat = 2.618
    range_period: PositiveInt = 14
    smooth_range: bool = True
    smoothing_period: PositiveInt = 27
    average_filter_changes: bool = True
    average_samples: PositiveInt = 2
    take_profit_percent: PositiveFloat = 100.0
    stop_loss_percent: PositiveFloat = 100.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01880095
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.031


class _ConditionalEma:
    """Update an EMA only when a sampled value is supplied."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value += (value - self.value) * alpha
        return self.value

    def reset(self) -> None:
        self.value = None


class _RangeFilterState:
    """Reproduce the source Type 1 close-based Average Change filter."""

    def __init__(
        self,
        *,
        range_quantity: float,
        range_period: int,
        smooth_range: bool,
        smoothing_period: int,
        average_filter_changes: bool,
        average_samples: int,
    ) -> None:
        self.range_quantity = range_quantity
        self.smooth_range = smooth_range
        self.average_filter_changes = average_filter_changes
        self._average_change = _ConditionalEma(range_period)
        self._smoothed_range = _ConditionalEma(smoothing_period)
        self._averaged_filter = _ConditionalEma(average_samples)
        self._previous_close: float | None = None
        self._raw_filter: float | None = None
        self._filtered_value: float | None = None
        self._direction = 0
        self._condition_state = 0

    def update(self, close: float) -> tuple[bool, bool] | None:
        """Return long and short reversal signals after the filter is ready."""
        if self._previous_close is None:
            self._previous_close = close
            self._raw_filter = close
            return None

        average_change = self._average_change.update(abs(close - self._previous_close))
        raw_range = self.range_quantity * average_change
        smoothed_range = self._smoothed_range.update(raw_range)
        current_range = smoothed_range if self.smooth_range else raw_range

        previous_raw_filter = self._raw_filter
        assert previous_raw_filter is not None
        raw_filter = previous_raw_filter
        if close - current_range > previous_raw_filter:
            raw_filter = close - current_range
        if close + current_range < previous_raw_filter:
            raw_filter = close + current_range
        self._raw_filter = raw_filter

        filter_changed = raw_filter != previous_raw_filter
        if self.average_filter_changes:
            if filter_changed:
                filtered_value = self._averaged_filter.update(raw_filter)
            else:
                filtered_value = self._averaged_filter.value
        else:
            filtered_value = raw_filter

        previous_filtered_value = self._filtered_value
        self._filtered_value = filtered_value
        previous_close = self._previous_close
        self._previous_close = close
        if filtered_value is None or previous_filtered_value is None:
            return None

        if filtered_value > previous_filtered_value:
            self._direction = 1
        elif filtered_value < previous_filtered_value:
            self._direction = -1

        long_condition = close > filtered_value and self._direction == 1 and close != previous_close
        short_condition = close < filtered_value and self._direction == -1 and close != previous_close
        previous_condition_state = self._condition_state
        if long_condition:
            self._condition_state = 1
        elif short_condition:
            self._condition_state = -1

        return (
            long_condition and previous_condition_state == -1,
            short_condition and previous_condition_state == 1,
        )

    def reset(self) -> None:
        self._average_change.reset()
        self._smoothed_range.reset()
        self._averaged_filter.reset()
        self._previous_close = None
        self._raw_filter = None
        self._filtered_value = None
        self._direction = 0
        self._condition_state = 0


def _protective_exit_triggered(
    *,
    close: float,
    average_price: float,
    is_long: bool,
    take_profit_percent: float,
    stop_loss_percent: float,
) -> bool:
    """Match the source strict close-based percentage exit comparisons."""
    take_profit_ratio = take_profit_percent / 100.0
    stop_loss_ratio = stop_loss_percent / 100.0
    if is_long:
        return (
            close > average_price * (1.0 + take_profit_ratio)
            or close < average_price * (1.0 - stop_loss_ratio)
        )
    return (
        close < average_price * (1.0 - take_profit_ratio)
        or close > average_price * (1.0 + stop_loss_ratio)
    )


class DualRangeFilterTrendTracking(Strategy):
    """Daily bidirectional port of FMZ strategy 441059.

    The fixed source options are Type 1, Close, and Average Change. Entries
    occur only when the persistent range-filter condition changes from the
    opposite direction. Open positions reverse on an opposite signal or close
    when a bar close strictly crosses the configured percentage threshold.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. A reversal closes the position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account
    flat with no pending orders. The added ``stop_loss_pct`` loss exit (the source
    percentage stop defaults to an inert 100%) closes when a completed bar's
    high/low breaches the percentage from the actual average entry price. Every
    stop or protective exit latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replacing the fixed
    order_quantity, close-then-open reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualRangeFilterTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._filter = self._new_filter()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_filter(self) -> _RangeFilterState:
        return _RangeFilterState(
            range_quantity=float(self.config.range_quantity),
            range_period=int(self.config.range_period),
            smooth_range=bool(self.config.smooth_range),
            smoothing_period=int(self.config.smoothing_period),
            average_filter_changes=bool(self.config.average_filter_changes),
            average_samples=int(self.config.average_samples),
        )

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
            self._filter.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        signals = self._filter.update(close)
        # A deferred reversal entry belongs to the bar that produced it only.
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
            is_long = is_short = False
        if signals is None:
            return
        long_signal, short_signal = signals
        if long_signal:
            self._reverse_to(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
            return
        if short_signal:
            self._reverse_to(OrderSide.SELL, close, is_long=is_long, is_short=is_short)
            return
        self._apply_protective_exit(close)

    def _apply_protective_exit(self, close: float) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        position = positions[0]
        if _protective_exit_triggered(
            close=close,
            average_price=float(position.avg_px_open),
            is_long=position.is_long,
            take_profit_percent=float(self.config.take_profit_percent),
            stop_loss_percent=float(self.config.stop_loss_percent),
        ):
            self._latch_exit(True)

    def _reverse_to(self, side: OrderSide, price: float, *, is_long: bool, is_short: bool) -> None:
        """Close an opposing position first; open only once actually flat."""
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._filter.reset()
        self._exit_pending = False
        self._deferred_entry = None
