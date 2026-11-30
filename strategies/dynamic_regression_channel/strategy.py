from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Iterable

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def linear_regression_endpoint(values: Iterable[float]) -> float:
    """Return the fitted value at the final index of a finite series."""
    samples = tuple(float(value) for value in values)
    size = len(samples)
    if size < 2:
        raise ValueError("Linear regression requires at least two values")
    x_mean = (size - 1) / 2.0
    y_mean = sum(samples) / size
    denominator = sum((index - x_mean) ** 2 for index in range(size))
    slope = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(samples)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (size - 1)


def crossed_up(current_a: float, previous_a: float, current_b: float, previous_b: float) -> bool:
    """Return whether series A crossed strictly above series B."""
    return current_a > current_b and previous_a <= previous_b


def crossed_down(current_a: float, previous_a: float, current_b: float, previous_b: float) -> bool:
    """Return whether series A crossed strictly below series B."""
    return current_a < current_b and previous_a >= previous_b


STRATEGY_SLUG = "dynamic-regression-channel"


class DynamicRegressionChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dynamic regression channel strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    slope_ema_period: PositiveInt = 21
    stop_ema_period: PositiveInt = 13
    slope_length: PositiveInt = 21
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DynamicRegressionChannel(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 442622.

    Managed runtime (Strategy Refactor V3): the source 10 percent-of-equity limit
    entry maps to ``order_fraction`` of ``initial_capital`` x ``leverage`` through
    the shared ``capital_fraction_decision`` with the Runtime exposure snapshot,
    priced at the limit level. Entries stay flat-only with no pending orders, so a
    regression reversal closes first and re-enters only once flat. A breached
    source stop level cancels open orders and latches a reduce-only exit until
    flat with nothing pending; shutdown cancels orders and closes reduce-only.
    After a restart a position without its signal-bar stop level (or without a
    strategy position record) is latch-closed, since no preset stop distance exists.
    """

    def __init__(self, config: DynamicRegressionChannelConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.slope_ema = ExponentialMovingAverage(config.slope_ema_period)
        self.stop_ema = ExponentialMovingAverage(config.stop_ema_period)
        self.slope_values: deque[float] = deque(maxlen=config.slope_length)
        self.regression_values: deque[float] = deque(maxlen=3)
        self.previous_close: float | None = None
        self.previous_stop_ema: float | None = None
        self.long_signal = False
        self.short_signal = False
        self.long_entry_level: float | None = None
        self.short_entry_level: float | None = None
        self.long_stop_level: float | None = None
        self.short_stop_level: float | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_close = self.previous_close
        previous_stop_ema = self.previous_stop_ema
        regression_ready = self._update_indicators(close)
        if self._protection_missing():
            # Restart lost the signal-bar stop (no preset distance): fail-safe latch close.
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not regression_ready:
            return

        long_entry_signal, short_entry_signal = self._regression_reversal()
        if long_entry_signal:
            self.long_signal = True
            self.short_signal = False
            self.long_entry_level = high
            self.long_stop_level = low
            self._exit_opposite(OrderSide.BUY)
        if short_entry_signal:
            self.short_signal = True
            self.long_signal = False
            self.short_entry_level = low
            self.short_stop_level = high
            self._exit_opposite(OrderSide.SELL)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if previous_close is not None and previous_stop_ema is not None:
            stop_cross_down = crossed_down(
                close,
                previous_close,
                self.stop_ema.value,
                previous_stop_ema,
            )
            stop_cross_up = crossed_up(
                close,
                previous_close,
                self.stop_ema.value,
                previous_stop_ema,
            )
            if (
                self.long_signal
                and is_long
                and stop_cross_down
                and self.long_entry_level is not None
                and low > self.long_entry_level
            ):
                self.long_stop_level = high
            if (
                self.short_signal
                and is_short
                and stop_cross_up
                and self.short_stop_level is not None
                and high < self.short_stop_level
            ):
                self.short_stop_level = low

        stop_hit = (
            is_long and self.long_stop_level is not None and close < self.long_stop_level
        ) or (
            is_short and self.short_stop_level is not None and close > self.short_stop_level
        )
        if self._exit_pending or stop_hit:
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
            return

        if (
            self.long_signal
            and not is_long
            and not is_short
            and self.long_entry_level is not None
            and close > self.long_entry_level
            and not self._has_pending_orders()
        ):
            self._submit_entry(OrderSide.BUY, self.long_entry_level)
        if (
            self.short_signal
            and not is_short
            and not is_long
            and self.short_entry_level is not None
            and close < self.short_entry_level
            and not self._has_pending_orders()
        ):
            self._submit_entry(OrderSide.SELL, self.short_entry_level)

    def _protection_missing(self) -> bool:
        """True when a net position has no stop level or no strategy position record."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return False
        if (is_long and self.long_stop_level is None) or (is_short and self.short_stop_level is None):
            return True
        return not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )

    def _update_indicators(self, close: float) -> bool:
        """Update both EMAs and the rolling regression, returning readiness."""
        self.slope_ema.update_raw(close)
        self.stop_ema.update_raw(close)
        self.slope_values.append(self.slope_ema.value)
        if len(self.slope_values) == self.config.slope_length:
            self.regression_values.append(linear_regression_endpoint(self.slope_values))
        self.previous_close = close
        self.previous_stop_ema = self.stop_ema.value
        return len(self.regression_values) >= 3

    def _regression_reversal(self) -> tuple[bool, bool]:
        """Return upward and downward reversals of the regression endpoint."""
        older, previous, current = self.regression_values
        return (
            crossed_up(current, previous, previous, older),
            crossed_down(current, previous, previous, older),
        )

    def _exit_opposite(self, entry_side: OrderSide) -> None:
        """Close the opposite position immediately when regression reverses."""
        if entry_side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if entry_side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, limit_price: float) -> None:
        """Submit the source limit entry using managed capital-fraction sizing."""
        assert self.instrument is not None
        try:
            price = self.instrument.make_price(limit_price)
        except ValueError as exc:
            self.log.warning(f"Unable to create entry price: {exc}")
            return
        quantity = self._qty(float(price))
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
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
        self._exit_pending = False
        self.slope_ema.reset()
        self.stop_ema.reset()
        self.slope_values.clear()
        self.regression_values.clear()
        self.previous_close = None
        self.previous_stop_ema = None
        self.long_signal = False
        self.short_signal = False
        self.long_entry_level = None
        self.short_entry_level = None
        self.long_stop_level = None
        self.short_stop_level = None
