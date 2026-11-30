from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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


def _wma(values: deque[float], period: int) -> float | None:
    """Return the Pine-style linearly weighted average of the latest window."""
    if len(values) < period:
        return None
    window = list(values)[-period:]
    denominator = period * (period + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def _pine_round(value: float) -> int:
    """Round a non-negative value using Pine's half-up rule."""
    return math.floor(value + 0.5)


class _PineEma:
    """Track an EMA using Pine's SMA seed and recursive update rule."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """Track RSI using the Wilder moving averages used by Pine."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous is None:
            self._previous = close
            return None
        delta = close - self._previous
        self._previous = close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = (
                self._average_gain * (self.period - 1) + gain
            ) / self.period
            self._average_loss = (
                self._average_loss * (self.period - 1) + loss
            ) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 0.0
        else:
            ratio = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)
        return self.value

    def reset(self) -> None:
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


@dataclass(frozen=True)
class SignalInputs:
    """Values required to reproduce the four executable Pine conditions."""

    close: float
    previous_close: float
    hull: float
    previous_hull: float
    fast_ema: float
    previous_fast_ema: float
    slow_ema: float
    rsi: float
    previous_rsi: float
    over_sold: float
    over_bought: float


@dataclass(frozen=True)
class Signals:
    """Entry and named-position exit decisions for one completed source bar."""

    enter_long: bool
    enter_short: bool
    close_long: bool
    close_short: bool


def evaluate_signals(values: SignalInputs) -> Signals:
    """Evaluate source conditions without changing their unusual threshold labels."""
    rising_hull = values.hull > values.previous_hull
    enter_short = (
        not rising_hull
        and values.close < values.slow_ema
        and values.previous_close > values.previous_fast_ema
    )
    enter_long = (
        rising_hull
        and values.close < values.fast_ema
        and values.previous_close > values.previous_fast_ema
    )
    close_short = values.previous_rsi >= values.over_bought and values.rsi < values.over_bought
    close_long = values.previous_rsi <= values.over_sold and values.rsi > values.over_sold
    return Signals(enter_long, enter_short, close_long, close_short)


STRATEGY_SLUG = "swing-hull-rsi-ema-strategy"


class SwingHullRsiEmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 500
    rsi_length: PositiveInt = 14
    over_sold: PositiveFloat = 70.0
    over_bought: PositiveFloat = 30.0
    fast_length: PositiveInt = 59
    fast_length_l: PositiveInt = 82
    slow_length: PositiveInt = 96
    slow_length_l: PositiveInt = 95
    stop_loss: PositiveFloat = 75.0
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SwingHullRsiEmaStrategy(Strategy):
    """Bar-based port of FMZ strategy 365668.

    The source enters with a fixed cash amount, uses Hull direction as its
    regime, and closes named positions on asymmetric RSI crossings. Its stop
    distance is ``stop_loss * 10`` instrument ticks.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the fixed cash amount maps to ``order_fraction``). Each
    entry is paired with a resting reduce-only stop-market order. An opposite entry
    cancels orders and closes the position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. An open
    position without a resting protective order (e.g. after a restart) gets its stop
    rebuilt from the actual average entry price; a net position without a strategy
    position record is closed through an exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart stop rebuild and exit latch.
    """

    def __init__(self, config: SwingHullRsiEmaStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss < 0.1:
            raise ValueError("stop_loss must be at least 0.1 (x10 ticks)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.period)
        self._half_period = max(1, _pine_round(period / 2))
        self._sqrt_period = max(1, _pine_round(math.sqrt(period)))
        self._closes: deque[float] = deque(maxlen=period + self._sqrt_period + 2)
        self._hull_differences: deque[float] = deque(maxlen=self._sqrt_period)
        self._fast_ema = _PineEma(int(config.fast_length))
        self._fast_ema_l = _PineEma(int(config.fast_length_l))
        self._slow_ema = _PineEma(int(config.slow_length))
        self._slow_ema_l = _PineEma(int(config.slow_length_l))
        self._rsi = _PineRsi(int(config.rsi_length))
        self._previous_close: float | None = None
        self._previous_hull: float | None = None
        self._previous_fast_ema: float | None = None
        self._previous_rsi: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        values = self._advance(bar.close.as_double())
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._protect_position()):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if values is None:
            return
        signals = evaluate_signals(values)

        if (is_long and signals.close_long) or (is_short and signals.close_short):
            self._close_position()
            return
        if signals.enter_short and not is_short:
            side = OrderSide.SELL
        elif signals.enter_long and not is_long:
            side = OrderSide.BUY
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, values.close)
            self._close_position()
            return
        if self._has_pending():
            # Flat with leftover orders: clear them and open on a later signal.
            self.cancel_all_orders(trade_id)
            return
        self._enter(side, values.close)

    def _advance(self, close: float) -> SignalInputs | None:
        self._closes.append(close)
        half_wma = _wma(self._closes, self._half_period)
        full_wma = _wma(self._closes, int(self.config.period))
        hull = None
        if half_wma is not None and full_wma is not None:
            self._hull_differences.append(2.0 * half_wma - full_wma)
            hull = _wma(self._hull_differences, self._sqrt_period)

        fast_ema = self._fast_ema.update(close)
        self._fast_ema_l.update(close)
        slow_ema = self._slow_ema.update(close)
        self._slow_ema_l.update(close)
        rsi = self._rsi.update(close)
        ready = all(
            value is not None
            for value in (
                hull,
                fast_ema,
                slow_ema,
                rsi,
                self._previous_close,
                self._previous_hull,
                self._previous_fast_ema,
                self._previous_rsi,
            )
        )
        result = None
        if ready:
            result = SignalInputs(
                close=close,
                previous_close=float(self._previous_close),
                hull=float(hull),
                previous_hull=float(self._previous_hull),
                fast_ema=float(fast_ema),
                previous_fast_ema=float(self._previous_fast_ema),
                slow_ema=float(slow_ema),
                rsi=float(rsi),
                previous_rsi=float(self._previous_rsi),
                over_sold=float(self.config.over_sold),
                over_bought=float(self.config.over_bought),
            )
        self._previous_close = close
        self._previous_hull = hull
        self._previous_fast_ema = fast_ema
        self._previous_rsi = rsi
        return result

    def _stop_distance(self) -> float:
        return float(self.config.stop_loss) * 10.0 * self.instrument.price_increment.as_double()

    def _submit_stop(self, entry_side: OrderSide, quantity, reference: float) -> None:
        distance = self._stop_distance()
        buy = entry_side == OrderSide.BUY
        stop_price = reference - distance if buy else reference + distance
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if buy else OrderSide.BUY,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop_price),
                reduce_only=True,
            ),
        )

    def _protect_position(self) -> bool:
        """Keep a resting reduce-only stop on the open position.

        Returns False when the net position has no strategy position record.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        if self._has_pending():
            return True
        position = positions[0]
        entry_side = OrderSide.BUY if position.is_long else OrderSide.SELL
        self._submit_stop(entry_side, position.quantity, float(position.avg_px_open))
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self._submit_stop(side, quantity, price)

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._hull_differences.clear()
        self._fast_ema.reset()
        self._fast_ema_l.reset()
        self._slow_ema.reset()
        self._slow_ema_l.reset()
        self._rsi.reset()
        self._previous_close = None
        self._previous_hull = None
        self._previous_fast_ema = None
        self._previous_rsi = None
