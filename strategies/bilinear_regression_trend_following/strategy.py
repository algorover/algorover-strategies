from __future__ import annotations

from collections import deque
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


class _LinearRegression:
    """Rolling least-squares endpoint compatible with Pine ``linreg``."""

    def __init__(self, length: int, offset: int) -> None:
        self.length = length
        self.offset = offset
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.length:
            self.value = None
            return None
        values = tuple(self._values)
        x_mean = (self.length - 1) / 2.0
        y_mean = sum(values) / self.length
        denominator = sum((index - x_mean) ** 2 for index in range(self.length))
        slope = 0.0
        if denominator != 0.0:
            slope = sum(
                (index - x_mean) * (sample - y_mean)
                for index, sample in enumerate(values)
            ) / denominator
        intercept = y_mean - slope * x_mean
        self.value = intercept + slope * (self.length - 1 - self.offset)
        return self.value


class _Ema:
    """Pine-style recursive EMA seeded from the first source value."""

    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value


def _cross_signals(
    previous_value: float | None,
    current_value: float,
    threshold: float,
) -> tuple[bool, bool]:
    """Return Pine-compatible crossover and crossunder signals."""
    if previous_value is None:
        return False, False
    return (
        current_value > threshold and previous_value <= threshold,
        current_value < threshold and previous_value >= threshold,
    )


class BilinearRegressionTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 13
    slow_length: PositiveInt = 55
    fast_offset: int = 0
    slow_offset: int = 0
    threshold: float = 0.0
    ema_length: PositiveInt = 200
    warmup_days: PositiveInt = 200
    max_total_exposure_fraction: PositiveFloat = 1.0


class BilinearRegressionTrendFollowing(Strategy):
    """Long-only dual linear-regression trend strategy from FMZ 432416.

    The strategy enters when the fast-minus-slow regression difference crosses
    above the threshold while the close is above its EMA. It closes the long
    when the difference crosses below the threshold. The source has no stop-loss
    or take-profit and evaluates on completed one-day bars.
    """

    def __init__(self, config: BilinearRegressionTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_offset < 0 or config.slow_offset < 0:
            raise ValueError("Regression offsets must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _LinearRegression(int(config.fast_length), config.fast_offset)
        self._slow = _LinearRegression(int(config.slow_length), config.slow_offset)
        self._ema = _Ema(int(config.ema_length))
        self._previous_difference: float | None = None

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

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if signals is None or self._has_pending():
            return
        enter_long, exit_long = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        ema = self._ema.update(close)
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        if fast is None or slow is None:
            return None
        difference = fast - slow
        crossover, crossunder = _cross_signals(
            self._previous_difference,
            difference,
            float(self.config.threshold),
        )
        self._previous_difference = difference
        return crossover and close > ema, crossunder

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
                strategy_slug="bilinear-regression-trend-following",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bilinear-regression-trend-following",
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
        self._fast = _LinearRegression(
            int(self.config.fast_length),
            self.config.fast_offset,
        )
        self._slow = _LinearRegression(
            int(self.config.slow_length),
            self.config.slow_offset,
        )
        self._ema = _Ema(int(self.config.ema_length))
        self._previous_difference = None
