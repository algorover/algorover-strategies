from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BidirectionalAdaptiveRangeFilterMomentumTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_quantity: PositiveFloat = 2.618
    range_period: PositiveInt = 14
    smooth_range: bool = True
    smoothing_period: PositiveInt = 27
    average_filter_changes: bool = True
    average_samples: PositiveInt = 2
    max_total_exposure_fraction: PositiveFloat = 0.03
    warmup_days: PositiveInt = 90


class _ConditionalEma:
    """Update an EMA only when the caller supplies a sampled value."""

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
        self._averaged_high = _ConditionalEma(average_samples)
        self._averaged_low = _ConditionalEma(average_samples)
        self._previous_close: float | None = None
        self._raw_filter: float | None = None
        self._filtered_value: float | None = None
        self._direction = 0
        self._condition_state = 0

    def update(self, close: float) -> tuple[bool, bool] | None:
        """Return ``(long_signal, short_signal)`` after the filter is ready."""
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

        high_band = raw_filter + current_range
        low_band = raw_filter - current_range
        filter_changed = raw_filter != previous_raw_filter
        if self.average_filter_changes:
            if filter_changed:
                filtered_value = self._averaged_filter.update(raw_filter)
                self._averaged_high.update(high_band)
                self._averaged_low.update(low_band)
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

        price_moved = close != previous_close
        long_condition = close > filtered_value and self._direction == 1 and price_moved
        short_condition = close < filtered_value and self._direction == -1 and price_moved
        previous_condition_state = self._condition_state
        if long_condition:
            self._condition_state = 1
        elif short_condition:
            self._condition_state = -1

        long_signal = long_condition and previous_condition_state == -1
        short_signal = short_condition and previous_condition_state == 1
        return long_signal, short_signal

    def reset(self) -> None:
        self._average_change.reset()
        self._smoothed_range.reset()
        self._averaged_filter.reset()
        self._averaged_high.reset()
        self._averaged_low.reset()
        self._previous_close = None
        self._raw_filter = None
        self._filtered_value = None
        self._direction = 0
        self._condition_state = 0


class BidirectionalAdaptiveRangeFilterMomentumTracking(Strategy):
    """Bidirectional port of FMZ strategy 439838.

    The source runs on daily closes with a Type 1 Average Change range filter.
    It enters only when the active long/short condition changes from the opposite
    condition, then reverses the position. The source defines no protective stop
    or take-profit order, so exits occur only on the opposite signal.
    """

    def __init__(self, config: BidirectionalAdaptiveRangeFilterMomentumTrackingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._filter = self._new_filter()
        self._pending_reversal: OrderSide | None = None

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
        signals = self._filter.update(bar.close.as_double())
        if self._has_pending():
            return
        if self._pending_reversal is not None:
            if self.portfolio.is_flat(self.config.instrument_id):
                side = self._pending_reversal
                self._pending_reversal = None
                self._submit_entry(side, bar.close.as_double())
            return
        if signals is None:
            return
        long_signal, short_signal = signals
        if long_signal:
            self._reverse_to(OrderSide.BUY, bar.close.as_double())
        elif short_signal:
            self._reverse_to(OrderSide.SELL, bar.close.as_double())

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Close an opposing position and defer entry until the account is flat."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self._pending_reversal = side
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def _submit_entry(self, side: OrderSide, price: float) -> None:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bidirectional-adaptive-range-filter-momentum-tracking",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bidirectional-adaptive-range-filter-momentum-tracking",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._filter.reset()
        self._pending_reversal = None
