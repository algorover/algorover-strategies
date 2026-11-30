from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


Action = Literal["OPEN_LONG", "CLOSE_LONG", "OPEN_SHORT", "CLOSE_SHORT"]


def crossover_action(
    previous_histogram: float,
    histogram: float,
    deal_state: int,
) -> tuple[Action | None, int]:
    """Return the FMZ action and next deal state for a histogram zero crossing."""
    long_signal = previous_histogram <= 0.0 and histogram > 0.0
    short_signal = previous_histogram >= 0.0 and histogram < 0.0

    if long_signal:
        if deal_state == -1:
            return "CLOSE_SHORT", 0
        return "OPEN_LONG", 1
    if short_signal:
        if deal_state == 1:
            return "CLOSE_LONG", 0
        return "OPEN_SHORT", -1
    return None, deal_state


class _RollingSma:
    """Maintain a fixed-window simple moving average for scalar values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = 0.0


class _Amacd:
    """Compute the default FMZ EMA-fast, SMA-slow, and SMA-signal histogram."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = _RollingSma(slow_period)
        self.signal = _RollingSma(signal_period)
        self.histogram = 0.0
        self.previous_histogram: float | None = None

    @property
    def initialized(self) -> bool:
        return self.signal.initialized and self.previous_histogram is not None

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return

        macd = self.fast.value - self.slow.value
        self.signal.update_raw(macd)
        if not self.signal.initialized:
            return

        next_histogram = macd - self.signal.value
        if self.previous_histogram is None:
            self.previous_histogram = next_histogram
        else:
            self.previous_histogram = self.histogram
        self.histogram = next_histogram

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.histogram = 0.0
        self.previous_histogram = None


class AmacdAllMovingAverageConvergenceDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the default FMZ AMACD crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 2


class AmacdAllMovingAverageConvergenceDivergence(Strategy):
    """Migrate the default trading behavior of FMZ strategy 362214."""

    def __init__(self, config: AmacdAllMovingAverageConvergenceDivergenceConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")

        self.instrument: Instrument | None = None
        self.indicator = _Amacd(
            config.fast_period,
            config.slow_period,
            config.signal_period,
        )
        self.deal_state = 0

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
            self.indicator.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self.indicator.update_raw(bar.close.as_double())
        if not self.indicator.initialized or self._has_pending_orders():
            return

        assert self.indicator.previous_histogram is not None
        action, next_state = crossover_action(
            self.indicator.previous_histogram,
            self.indicator.histogram,
            self.deal_state,
        )
        if action is None:
            return

        self.deal_state = next_state
        if action == "OPEN_LONG":
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif action == "OPEN_SHORT":
            self._enter(OrderSide.SELL, bar.close.as_double())
        else:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="amacd_all_moving_average_convergence_divergence", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="amacd_all_moving_average_convergence_divergence", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.deal_state = 0
