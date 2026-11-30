from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    """Incremental RSI using the Wilder averages used by Pine ``rsi``."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._average_gain = sum(self._seed_gains) / self.length
            self._average_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.length
            self._average_loss = (self._average_loss * weight + loss) / self.length
        if self._average_loss == 0.0:
            return 100.0
        ratio = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + ratio)


class _StochKd:
    """Pine-compatible Stochastic K with SMA smoothing for K and D."""

    def __init__(self, length: int, smooth_k: int, smooth_d: int) -> None:
        self._lows: deque[float] = deque(maxlen=length)
        self._highs: deque[float] = deque(maxlen=length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=smooth_d)
        self.previous_k: float | None = None
        self.previous_d: float | None = None
        self.k: float | None = None
        self.d: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._lows) < self._lows.maxlen:
            return None, None
        highest = max(self._highs)
        lowest = min(self._lows)
        raw_k = 100.0 * (close - lowest) / (highest - lowest) if highest != lowest else 50.0
        self._raw_k.append(raw_k)
        if len(self._raw_k) < self._raw_k.maxlen:
            return None, None
        next_k = sum(self._raw_k) / len(self._raw_k)
        self._k_values.append(next_k)
        if len(self._k_values) < self._k_values.maxlen:
            return None, None
        next_d = sum(self._k_values) / len(self._k_values)
        self.previous_k = self.k
        self.previous_d = self.d
        self.k = next_k
        self.d = next_d
        return next_k, next_d

    def crossed_up(self) -> bool:
        return (
            self.k is not None
            and self.d is not None
            and self.previous_k is not None
            and self.previous_d is not None
            and self.k >= self.d
            and self.previous_k <= self.previous_d
        )


def _is_hidden_bullish(
    current_oscillator: float,
    current_low: float,
    previous_oscillator: float,
    previous_low: float,
    bars_since_shifted_pivot: int,
    range_lower: int,
    range_upper: int,
) -> bool:
    """Return the source condition for two confirmed oscillator pivot lows."""

    return (
        range_lower <= bars_since_shifted_pivot <= range_upper
        and current_oscillator < previous_oscillator
        and current_low > previous_low
    )


class _HiddenBullishDetector:
    """Confirm oscillator pivots and retain the source's ten-bar signal window."""

    def __init__(self, left: int, right: int, range_lower: int, range_upper: int) -> None:
        self._left = left
        self._right = right
        self._range_lower = range_lower
        self._range_upper = range_upper
        self._oscillators: deque[float] = deque(maxlen=left + right + 1)
        self._lows: deque[float] = deque(maxlen=left + right + 1)
        self._index = -1
        self._previous_pivot: tuple[int, float, float] | None = None
        self._last_hidden_confirmation: int | None = None

    def update(self, oscillator: float, low: float) -> bool:
        self._index += 1
        signal_active = (
            self._last_hidden_confirmation is not None
            and 1 <= self._index - self._last_hidden_confirmation <= 10
        )
        self._oscillators.append(oscillator)
        self._lows.append(low)
        if len(self._oscillators) < self._oscillators.maxlen:
            return signal_active
        values = list(self._oscillators)
        candidate_index = self._left
        candidate = values[candidate_index]
        neighbors = values[:candidate_index] + values[candidate_index + 1 :]
        if not all(candidate < value for value in neighbors):
            return signal_active
        candidate_low = list(self._lows)[candidate_index]
        if self._previous_pivot is not None:
            previous_confirmation, previous_oscillator, previous_low = self._previous_pivot
            spacing = self._index - previous_confirmation - 1
            if _is_hidden_bullish(
                candidate,
                candidate_low,
                previous_oscillator,
                previous_low,
                spacing,
                self._range_lower,
                self._range_upper,
            ):
                self._last_hidden_confirmation = self._index
        self._previous_pivot = (self._index, candidate, candidate_low)
        return signal_active


STRATEGY_SLUG = "ema-rsi-hidden-divergence-trend"


class EmaRsiHiddenDivergenceTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 250
    stoch_length: PositiveInt = 4
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 4
    rsi_length: PositiveInt = 14
    pivot_left: PositiveInt = 19
    pivot_right: PositiveInt = 1
    range_upper: PositiveInt = 20
    range_lower: PositiveInt = 4
    profit_factor: PositiveFloat = 1.6
    stop_lookback: PositiveInt = 38
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class EmaRsiHiddenDivergenceTrend(Strategy):
    """Long-only EMA, Stochastic, and hidden bullish RSI divergence strategy.

    This ports FMZ strategy 440847 on one-minute bars. A long entry requires the
    fast EMA above the slow EMA, the prior three closes above their fast EMA,
    a current Stochastic K/D cross, and a hidden bullish divergence confirmed
    one to ten bars earlier. The stop is the lowest low from the prior lookback
    window and the take profit is a fixed multiple of the entry-to-stop risk.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A stop or take-profit breach on a completed bar, or a long
    position without known brackets (restart/external), closes reduce-only and latches
    (cancel open orders, keep closing) until actually flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: EmaRsiHiddenDivergenceTrendConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.range_lower > config.range_upper:
            raise ValueError("range_lower must not exceed range_upper")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._stoch = _StochKd(
            int(config.stoch_length),
            int(config.stoch_smooth_k),
            int(config.stoch_smooth_d),
        )
        self._divergence = _HiddenBullishDetector(
            int(config.pivot_left),
            int(config.pivot_right),
            int(config.range_lower),
            int(config.range_upper),
        )
        self._close_ema_history: deque[tuple[float, float]] = deque(maxlen=4)
        self._prior_lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        result = self._advance(bar, trade=True)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or (in_position and self._bracket_hit(
            is_long, bar.high.as_double(), bar.low.as_double(),
        )):
            self._latch_exit(in_position)
            return
        if in_position or result is None:
            return
        long_signal, entry_stop = result
        if long_signal and entry_stop is not None and not self._has_pending():
            self._enter(bar.close.as_double(), entry_stop)

    def _bracket_hit(self, is_long: bool, high: float, low: float) -> bool:
        if not is_long or self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Short or unknown-bracket position (restart/external): exit rather than hold.
            return True
        return low <= self._stop_price or high >= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_bracket()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        stop_candidate = min(self._prior_lows) if len(self._prior_lows) == self._prior_lows.maxlen else None
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        oscillator = self._rsi.update(close)
        self._stoch.update(high, low, close)
        self._prior_lows.append(low)
        if not self._ema_fast.initialized or not self._ema_slow.initialized or oscillator is None:
            return None
        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        hidden_active = self._divergence.update(oscillator, low)
        prior_three_above = len(self._close_ema_history) >= 3 and all(
            prior_close > prior_ema for prior_close, prior_ema in list(self._close_ema_history)[-3:]
        )
        long_signal = fast > slow and prior_three_above and self._stoch.crossed_up() and hidden_active
        self._close_ema_history.append((close, fast))
        if not trade:
            return None
        return long_signal, stop_candidate

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, entry_price: float, stop_price: float) -> None:
        if stop_price >= entry_price:
            return
        quantity = self._qty(entry_price)
        if quantity is None:
            return
        self._stop_price = stop_price
        risk = entry_price - stop_price
        self._take_profit_price = entry_price + risk * float(self.config.profit_factor)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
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
    def _reset_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._reset_bracket()
        self._exit_pending = False
