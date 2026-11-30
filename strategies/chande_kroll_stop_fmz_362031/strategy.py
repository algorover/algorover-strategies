from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class PineRma:
    """Calculate Pine's RMA using an SMA seed and Wilder updates."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float | None) -> None:
        if value is None:
            return
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = ((self.period - 1) * self.value + value) / self.period

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


@dataclass(frozen=True)
class IndicatorState:
    """Return one bar's close, stop levels, and ADX value."""

    close: float
    stop_long: float | None
    stop_short: float | None
    adx: float | None


@dataclass(frozen=True)
class EntrySignals:
    """Return the source's two entry events for one closed bar."""

    enter_long: bool
    enter_short: bool


class ChandeKrollIndicator:
    """Calculate the two-stage Chande-Kroll stops and source ADX."""

    def __init__(self, p: int, x: float, q: int, di_length: int, adx_smoothing: int) -> None:
        self.p = p
        self.x = x
        self.q = q
        self._highs: deque[float] = deque(maxlen=p)
        self._lows: deque[float] = deque(maxlen=p)
        self._first_high_stops: deque[float] = deque(maxlen=q)
        self._first_low_stops: deque[float] = deque(maxlen=q)
        self._atr = PineRma(p)
        self._di_tr = PineRma(di_length)
        self._plus_dm = PineRma(di_length)
        self._minus_dm = PineRma(di_length)
        self._adx = PineRma(adx_smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> IndicatorState:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._atr.update(true_range)
        self._di_tr.update(true_range)

        plus_dm: float | None = None
        minus_dm: float | None = None
        if self._previous_high is not None and self._previous_low is not None:
            up = high - self._previous_high
            down = self._previous_low - low
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0
        self._plus_dm.update(plus_dm)
        self._minus_dm.update(minus_dm)

        self._highs.append(high)
        self._lows.append(low)
        stop_short: float | None = None
        stop_long: float | None = None
        if len(self._highs) == self.p and self._atr.value is not None:
            self._first_high_stops.append(max(self._highs) - self.x * self._atr.value)
            self._first_low_stops.append(min(self._lows) + self.x * self._atr.value)
            if len(self._first_high_stops) == self.q:
                stop_short = max(self._first_high_stops)
                stop_long = min(self._first_low_stops)

        adx: float | None = None
        if (
            self._di_tr.value is not None
            and self._plus_dm.value is not None
            and self._minus_dm.value is not None
        ):
            if self._di_tr.value == 0.0:
                plus = 0.0
                minus = 0.0
            else:
                plus = 100.0 * self._plus_dm.value / self._di_tr.value
                minus = 100.0 * self._minus_dm.value / self._di_tr.value
            total = plus + minus
            self._adx.update(100.0 * abs(plus - minus) / (total if total else 1.0))
            adx = self._adx.value

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        return IndicatorState(close, stop_long, stop_short, adx)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._first_high_stops.clear()
        self._first_low_stops.clear()
        self._atr.reset()
        self._di_tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None


def evaluate_signals(
    previous: IndicatorState | None,
    current: IndicatorState,
    adx_threshold: float,
) -> EntrySignals:
    """Apply Pine cross semantics and its strict ADX filter."""
    if (
        previous is None
        or previous.stop_long is None
        or previous.stop_short is None
        or current.stop_long is None
        or current.stop_short is None
        or current.adx is None
        or current.adx <= adx_threshold
    ):
        return EntrySignals(False, False)
    return EntrySignals(
        current.close < current.stop_long and previous.close >= previous.stop_long,
        current.close > current.stop_short and previous.close <= previous.stop_short,
    )


def next_position_side(current: PositionSide, signals: EntrySignals) -> PositionSide:
    """Apply both source entries in order, with its short entry evaluated last."""
    target = current
    if signals.enter_long:
        target = 1
    if signals.enter_short:
        target = -1
    return target


class ChandeKrollStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 362031."""

    instrument_id: InstrumentId
    bar_type: BarType
    p: PositiveInt = 10
    x: PositiveInt = 1
    q: PositiveInt = 9
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 20.0
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1


class ChandeKrollStopStrategy(Strategy):
    """Trade source-direction Chande-Kroll crosses with its ADX filter."""

    def __init__(self, config: ChandeKrollStopConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.indicator = ChandeKrollIndicator(
            config.p,
            float(config.x),
            config.q,
            config.di_length,
            config.adx_smoothing,
        )
        self._previous_state: IndicatorState | None = None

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
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        current = self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        signals = evaluate_signals(
            self._previous_state,
            current,
            float(self.config.adx_threshold),
        )
        self._previous_state = current
        if not allow_orders:
            return
        current_side = self._current_side()
        target_side = next_position_side(current_side, signals)
        if target_side == current_side:
            return
        multiplier = 2.0 if current_side != 0 else 1.0
        self._submit_market_order(target_side, current.close, strategy_size_multiplier=multiplier)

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

    def _submit_market_order(self, target: PositionSide, price: float, *, strategy_size_multiplier: float = 1.0) -> None:
        """Submit managed sizing for a flat entry or netting reversal."""
        assert self.instrument is not None
        quantity = self._managed_quantity(price, strategy_size_multiplier=strategy_size_multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="chande-kroll-stop-fmz-362031", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chande-kroll-stop-fmz-362031", instrument_id=str(self.config.instrument_id),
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
        self.indicator.reset()
        self._previous_state = None
