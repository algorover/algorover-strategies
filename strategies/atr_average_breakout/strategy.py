from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class SimpleMovingAverage:
    """Maintain the source close-price simple moving average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, close: float) -> None:
        self._values.append(close)
        self._sum += close
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        self.value = self._sum / self.period if len(self._values) == self.period else None

    def reset(self) -> None:
        self.value = None
        self._values.clear()
        self._sum = 0.0


@dataclass(frozen=True)
class BreakoutSignals:
    """Return structure for the source's four independent bar conditions."""

    enter_long: bool
    enter_short: bool
    exit_long: bool
    exit_short: bool


def evaluate_signals(
    *,
    high: float,
    low: float,
    average: float,
    atr: float,
    multiplier: float,
    stop_loss_percentage: float,
    take_profit_percentage: float,
) -> BreakoutSignals:
    """Evaluate strict Pine comparisons against bands from the current bar."""
    upper_bound = average + multiplier * atr
    lower_bound = average - multiplier * atr
    is_consolidating = high < upper_bound and low > lower_bound
    return BreakoutSignals(
        enter_long=high > upper_bound and not is_consolidating,
        enter_short=low < lower_bound and not is_consolidating,
        exit_long=(
            low < average - atr * stop_loss_percentage
            or high > average + atr * take_profit_percentage
        ),
        exit_short=(
            high > average + atr * stop_loss_percentage
            or low < average - atr * take_profit_percentage
        ),
    )


def next_position_side(current: PositionSide, signals: BreakoutSignals) -> PositionSide:
    """Resolve source statement order into one net-position action for a closed bar."""
    if current == 0:
        if signals.enter_short:
            return -1
        if signals.enter_long:
            return 1
        return 0
    if current == 1:
        if signals.enter_short:
            return -1
        return 0 if signals.exit_long else 1
    if signals.enter_long:
        return 1
    return 0 if signals.exit_short else -1


def risk_position_size(equity: float, risk_percentage: float, atr: float) -> float:
    """Return the source quantity calculated as equity risk divided by ATR."""
    if equity <= 0.0 or atr <= 0.0:
        return 0.0
    return equity * (risk_percentage / 100.0) / atr


def atr_risk_size_multiplier(risk_percentage: float, price: float, atr: float) -> float:
    """Map source equity-risk / ATR sizing to a bounded dimensionless multiplier."""
    if risk_percentage <= 0.0 or price <= 0.0 or atr <= 0.0:
        return 0.0
    return (risk_percentage / 100.0) * (price / atr)


class AtrAverageBreakoutConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 451698."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    risk_percentage: PositiveFloat = 1.0
    stop_loss_percentage: PositiveFloat = 1.0
    take_profit_percentage: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AtrAverageBreakoutStrategy(Strategy):
    """Trade hourly ATR/SMA breakouts with source-compatible risk sizing and exits."""

    def __init__(self, config: AtrAverageBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.atr = WilderAtr(config.length)
        self.average = SimpleMovingAverage(config.length)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update(high, low, close)
        self.average.update(close)
        if not allow_orders or self.atr.value is None or self.average.value is None:
            return

        signals = evaluate_signals(
            high=high,
            low=low,
            average=self.average.value,
            atr=self.atr.value,
            multiplier=float(self.config.multiplier),
            stop_loss_percentage=float(self.config.stop_loss_percentage),
            take_profit_percentage=float(self.config.take_profit_percentage),
        )
        if self._has_pending():
            return
        current = self._current_side()
        target = next_position_side(current, signals)
        if target == current:
            return
        if target == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_managed_entry(
            target,
            close,
            reverse_quantity=self._open_quantity() if current != 0 else 0.0,
        )

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_managed_entry(
        self,
        target: PositionSide,
        price: float,
        *,
        reverse_quantity: float,
    ) -> None:
        """Size the replacement target, count existing gross, then submit netting quantity."""
        assert self.instrument is not None
        if self.atr.value is None:
            return
        multiplier = atr_risk_size_multiplier(
            float(self.config.risk_percentage),
            price,
            float(self.atr.value),
        )
        if multiplier <= 0.0:
            return
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=multiplier,
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            target_quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            submitted_raw = target_quantity.as_double() + max(reverse_quantity, 0.0)
            quantity = round_order_quantity(
                raw_quantity=submitted_raw,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=target_quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-average-breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="atr-average-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": target_quantity.as_double(),
                "submitted_quantity": quantity.as_double(),
                "reversal_exit_quantity": max(reverse_quantity, 0.0),
                "leverage": decision.leverage,
                "strategy_size_multiplier": multiplier,
            },
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.average.reset()
