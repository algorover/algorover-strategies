from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import fsum

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kama-macd-adaptive-trend"


class KamaState:
    """Calculate the source script's recursive KAMA from completed closes."""

    def __init__(self, length: int, fast_length: int, slow_length: int) -> None:
        if min(length, fast_length, slow_length) < 1:
            raise ValueError("KAMA periods must be positive")
        self.length = length
        self.fast_length = fast_length
        self.slow_length = slow_length
        self._closes: deque[float] = deque(maxlen=length + 1)
        self.value: float | None = None
        self.previous: float | None = None

    def update(self, close: float) -> float | None:
        """Update the recurrence and return a value after the source lookback exists."""
        self._closes.append(close)
        if len(self._closes) < self.length + 1:
            return None

        values = tuple(self._closes)
        volatility = fsum(
            abs(values[index] - values[index - 1])
            for index in range(1, len(values))
        )
        efficiency_ratio = abs(values[-1] - values[0]) / volatility if volatility else 0.0
        fast_constant = 2.0 / (self.fast_length + 1.0)
        slow_constant = 2.0 / (self.slow_length + 1.0)
        smoothing = (
            efficiency_ratio * (fast_constant - slow_constant) + slow_constant
        ) ** 2

        self.previous = self.value
        if self.value is None:
            self.value = close
        else:
            self.value += smoothing * (close - self.value)
        return self.value

    def reset(self) -> None:
        """Clear the recurrence and its source history."""
        self._closes.clear()
        self.value = None
        self.previous = None


class EmaState:
    """Calculate a Pine-compatible EMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Update the EMA, returning None until its seed window is complete."""
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = fsum(self._seed) / self.length
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value += alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        """Clear the EMA and its seed window."""
        self._seed.clear()
        self.value = None


class MacdState:
    """Calculate the MACD line and its signal EMA from completed closes."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        if fast_length >= slow_length:
            raise ValueError("MACD fast_length must be less than slow_length")
        self.fast = EmaState(fast_length)
        self.slow = EmaState(slow_length)
        self.signal = EmaState(signal_length)

    def update(self, close: float) -> tuple[float, float] | None:
        """Return the MACD and signal lines once both are fully initialized."""
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        if fast is None or slow is None:
            return None
        macd = fast - slow
        signal = self.signal.update(macd)
        if signal is None:
            return None
        return macd, signal

    def reset(self) -> None:
        """Clear all component EMA state."""
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()


class AtrState:
    """Calculate Pine ATR as an RMA of true range."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("ATR length must be positive")
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update ATR from one completed OHLC bar."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.length:
                return None
            self.value = fsum(self._seed) / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + true_range) / self.length
        return self.value

    def reset(self) -> None:
        """Clear ATR state and source history."""
        self._seed.clear()
        self.previous_close = None
        self.value = None


def crossover(
    current_left: float,
    current_right: float,
    previous_left: float | None,
    previous_right: float | None,
) -> bool:
    """Return the Pine crossover result for two current and prior values."""
    return (
        previous_left is not None
        and previous_right is not None
        and current_left > current_right
        and previous_left <= previous_right
    )


def crossunder(
    current_left: float,
    current_right: float,
    previous_left: float | None,
    previous_right: float | None,
) -> bool:
    """Return the Pine crossunder result for two current and prior values."""
    return (
        previous_left is not None
        and previous_right is not None
        and current_left < current_right
        and previous_left >= previous_right
    )


def signal_action(
    *,
    close: float,
    kama: float,
    previous_close: float | None,
    previous_kama: float | None,
    macd: float,
    macd_signal: float,
    is_long: bool,
) -> str | None:
    """Map the source entry and signal-exit conditions to one action."""
    if is_long and crossunder(close, kama, previous_close, previous_kama):
        if macd < macd_signal:
            return "exit_long"
    if not is_long and crossover(close, kama, previous_close, previous_kama):
        if macd > macd_signal:
            return "enter_long"
    return None


def risk_exit(
    *,
    low: float,
    high: float,
    stop_loss: float | None,
    take_profit: float | None,
) -> str | None:
    """Evaluate protective levels active from the preceding completed bar.

    A bar that touches both levels is resolved to the stop because OHLC data does
    not expose intrabar ordering. This deterministic rule avoids look-ahead.
    """
    if stop_loss is not None and low <= stop_loss:
        return "stop_loss"
    if take_profit is not None and high >= take_profit:
        return "take_profit"
    return None


class KamaMacdAdaptiveTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the supplied FMZ KAMA and MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    kama_length: PositiveInt = 50
    kama_fast_length: PositiveInt = 3
    kama_slow_length: PositiveInt = 30
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 3.0
    macd_fast_length: PositiveInt = 26
    macd_slow_length: PositiveInt = 52
    macd_signal_length: PositiveInt = 18
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 70
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class KamaMacdAdaptiveTrend(Strategy):
    """Trade the source long-only KAMA crossover with MACD confirmation.

    The source's 10% position size is mapped to managed ``order_fraction`` 0.1 at
    leverage 1. The ATR stop/target levels are re-anchored to each bar close, so they
    are signal exits rather than a loss bound from the entry.

    Managed runtime: one long position sized by the shared capital-fraction decision
    against the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit
    closes reduce-only when a completed bar low breaches the percentage below the
    actual average fill, then latches (cancel open orders, keep closing) until flat
    with nothing pending; no entry is placed on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: KamaMacdAdaptiveTrendConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.kama = KamaState(
            config.kama_length,
            config.kama_fast_length,
            config.kama_slow_length,
        )
        self.macd = MacdState(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.atr = AtrState(config.atr_length)
        self._previous_close: float | None = None
        self._stop_loss: float | None = None
        self._take_profit: float | None = None
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.kama_fast_length >= self.config.kama_slow_length:
            raise ValueError("kama_fast_length must be less than kama_slow_length")
        if self.config.macd_fast_length >= self.config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required_bars = max(
            self.config.kama_length + 1,
            self.config.macd_slow_length + self.config.macd_signal_length - 1,
            self.config.atr_length,
        )
        required = self.config.bar_type.spec.timedelta * required_bars
        if timedelta(days=self.config.warmup_days) < required:
            raise ValueError(f"warmup_days must cover at least {required}")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_close = self._previous_close
        values = self._update_indicators(bar)
        kama, macd_values, atr = values
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )):
            if self._latch_exit(is_long):
                return
            is_long = False
        if kama is None or macd_values is None or atr is None or self._has_pending_orders():
            return

        if is_long and risk_exit(
            low=low,
            high=high,
            stop_loss=self._stop_loss,
            take_profit=self._take_profit,
        ) is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            macd, macd_signal = macd_values
            action = signal_action(
                close=close,
                kama=kama,
                previous_close=previous_close,
                previous_kama=self.kama.previous,
                macd=macd,
                macd_signal=macd_signal,
                is_long=is_long,
            )
            if action == "enter_long":
                self._enter_long(close)
            elif action == "exit_long":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._stop_loss = close - atr * float(self.config.atr_multiplier)
        self._take_profit = close + atr * float(self.config.atr_multiplier)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _update_indicators(
        self,
        bar: Bar,
    ) -> tuple[float | None, tuple[float, float] | None, float | None]:
        close = bar.close.as_double()
        kama = self.kama.update(close)
        macd = self.macd.update(close)
        atr = self.atr.update(bar.high.as_double(), bar.low.as_double(), close)
        self._previous_close = close
        return kama, macd, atr

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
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
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self.kama.reset()
        self.macd.reset()
        self.atr.reset()
        self._previous_close = None
        self._stop_loss = None
        self._take_profit = None
        self._exit_pending = False
