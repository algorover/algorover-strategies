from __future__ import annotations

from collections import deque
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

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update the ATR and return its current value, or None during warm-up."""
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
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class AtrHighestStop:
    """Calculate highest(high - multiplier * ATR, lookback) on closed bars."""

    def __init__(self, atr_period: int, hhv_period: int, multiplier: float) -> None:
        if hhv_period <= 0:
            raise ValueError("hhv_period must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.atr = WilderAtr(atr_period)
        self.hhv_period = hhv_period
        self.multiplier = multiplier
        self.value: float | None = None
        self._candidates: deque[float] = deque(maxlen=hhv_period)

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update the source expression and return the current highest value."""
        atr = self.atr.update(high, low, close)
        if atr is None:
            return None
        self._candidates.append(high - self.multiplier * atr)
        if len(self._candidates) < self.hhv_period:
            return None
        self.value = max(self._candidates)
        return self.value

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self._candidates.clear()


def crossover_direction(
    previous_close: float | None,
    previous_stop: float | None,
    close: float,
    stop: float | None,
) -> PositionSide:
    """Return 1 for a crossover, -1 for a crossunder, and 0 otherwise."""
    if previous_close is None or previous_stop is None or stop is None:
        return 0
    if close > stop and previous_close <= previous_stop:
        return 1
    if close < stop and previous_close >= previous_stop:
        return -1
    return 0


def reversal_order_quantity(
    *,
    current_side: PositionSide,
    signal: PositionSide,
    configured_quantity: float,
    open_quantity: float,
) -> float:
    """Return source entry size plus the open quantity when reversing."""
    if signal == 0 or signal == current_side:
        return 0.0
    if current_side != 0:
        return configured_quantity + open_quantity
    return configured_quantity


class AtrAdjustableTrailingStopLossConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 430150."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 5
    hhv_period: PositiveInt = 10
    multiplier: PositiveFloat = 2.5
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AtrAdjustableTrailingStopLossStrategy(Strategy):
    """Reverse positions when the close crosses the ATR highest stop line."""

    def __init__(self, config: AtrAdjustableTrailingStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.stop_line = AtrHighestStop(
            config.atr_period,
            config.hhv_period,
            config.multiplier,
        )
        self._previous_close: float | None = None
        self._previous_stop: float | None = None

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
        close = bar.close.as_double()
        stop = self.stop_line.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        signal = crossover_direction(
            self._previous_close,
            self._previous_stop,
            close,
            stop,
        )
        self._previous_close = close
        self._previous_stop = stop
        if not allow_orders or signal == 0:
            return

        current_side = self._current_side()
        if current_side != 0 and signal != current_side:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(signal, close)
            return
        if current_side == 0:
            if self._has_pending():
                return
            self._enter(signal, close)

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

    def _enter(self, signal: PositionSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="atr-adjustable-trailing-stop-loss", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="atr-adjustable-trailing-stop-loss", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.stop_line.reset()
        self._previous_close = None
        self._previous_stop = None
