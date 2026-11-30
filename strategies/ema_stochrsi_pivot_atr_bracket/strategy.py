from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-stochrsi-pivot-atr-bracket"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


@dataclass(frozen=True)
class _BarState:
    k: float
    d: float
    close: float
    ema_fast: float
    ema_slow: float
    atr_down: float
    atr_up: float
    long_armed_prev: bool
    short_armed_prev: bool
    recent_k_low: float | None
    previous_k_low: float | None
    recent_k_high: float | None
    previous_k_high: float | None
    stoch_cross_up: bool
    stoch_cross_down: bool


class EmaStochrsiPivotAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 50
    ema_slow: PositiveInt = 200
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 0.7
    reward_risk_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaStochrsiPivotAtrBracket(Strategy):
    """Dual EMA trend filter, StochRSI pivot confirm, ATR bracket exits.

    FMZ index 4789 (欧玛与阿波罗双轨交易策略Oma-and-Apollo-Dual-Rail-Trading-Strategy.md).
    Executable Pine is ``2 EMA + Stoch RSI + ATR [Pt]``: armed pullback zones,
    StochRSI K/D cross with higher-low / lower-high pivot on K, and ATR band
    stop with reward-to-risk take profit. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): openings go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. An opposite entry
    signal closes the open position reduce-only first and defers the new entry (with
    its signal-bar bracket) until ``on_position_closed`` proves the account flat with
    no pending orders. A bracket hit, or an open position with no recorded bracket
    (e.g. after a restart), cancels open orders and closes reduce-only through a
    persistent exit latch; no entry is taken on that path.
    """

    def __init__(self, config: EmaStochrsiPivotAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.01:
            raise ValueError("atr_multiplier must be at least 0.01")
        if config.reward_risk_ratio < 0.01:
            raise ValueError("reward_risk_ratio must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.EXPONENTIAL)
        self.rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        hist = int(config.stochastic_length) + int(config.smooth_k) + int(config.smooth_d) + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._raw_stoch_hist: deque[float] = deque(maxlen=int(config.smooth_k))
        self._k_for_d: deque[float] = deque(maxlen=int(config.smooth_d) + 2)
        self._k_series: deque[float] = deque(maxlen=5)
        self._pivot_lows: deque[tuple[int, float]] = deque(maxlen=8)
        self._pivot_highs: deque[tuple[int, float]] = deque(maxlen=8)
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._long_armed = False
        self._short_armed = False
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0
        self._bar_index = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif self._has_pending():
            return
        elif in_position and self._bracket_hit(bar, is_long=is_long):
            self._latch_exit(in_position)
            # The source treats the bar as flat after the bracket exit for arming.
            self._update_arms(state, flat=True)
            return

        self._update_arms(state, flat=not in_position)

        rr = float(self.config.reward_risk_ratio)
        if self._long_entry(state) and not is_long:
            entry = (OrderSide.BUY, state.close, state.atr_down,
                     state.close + (state.close - state.atr_down) * rr)
        elif self._short_entry(state) and not is_short:
            entry = (OrderSide.SELL, state.close, state.atr_up,
                     state.close - (state.atr_up - state.close) * rr)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        if not self._enter(side, price):
            return
        if side == OrderSide.BUY:
            self._long_sl = stop
            self._long_tp = target
        else:
            self._short_sl = stop
            self._short_tp = target

    def _update_arms(self, state: _BarState, *, flat: bool) -> None:
        ema_bull = state.ema_fast > state.ema_slow
        ema_bear = state.ema_fast < state.ema_slow

        new_long_arm = ema_bull and state.close < state.ema_fast and state.k < float(
            self.config.oversold_level
        ) and flat
        new_short_arm = ema_bear and state.close > state.ema_fast and state.k > float(
            self.config.overbought_level
        ) and flat

        if state.long_armed_prev:
            self._long_armed = not (
                self._long_entry(state)
                or ema_bear
                or self._short_entry(state)
            )
        else:
            self._long_armed = new_long_arm

        if state.short_armed_prev:
            self._short_armed = not (
                self._short_entry(state)
                or ema_bull
                or self._long_entry(state)
            )
        else:
            self._short_armed = new_short_arm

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _long_entry(self, state: _BarState) -> bool:
        if not state.long_armed_prev:
            return False
        if state.recent_k_low is None or state.previous_k_low is None:
            return False
        return state.stoch_cross_up and state.recent_k_low > state.previous_k_low

    def _short_entry(self, state: _BarState) -> bool:
        if not state.short_armed_prev:
            return False
        if state.recent_k_high is None or state.previous_k_high is None:
            return False
        return state.stoch_cross_down and state.recent_k_high < state.previous_k_high

    def _advance(self, bar: Bar, *, trade: bool) -> _BarState | None:
        long_armed_prev = self._long_armed
        short_armed_prev = self._short_armed
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._atr.handle_bar(bar)
        self.rsi.update_raw(close)

        if not all(
            indicator.initialized for indicator in (self._ema_fast, self._ema_slow, self._atr, self.rsi)
        ):
            self._bar_index += 1
            return None

        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
        raw_stoch = self._raw_stochastic()
        if raw_stoch is not None:
            self._raw_stoch_hist.append(raw_stoch)
        k = self._smooth_raw_k()
        if k is None:
            self._bar_index += 1
            return None

        self._k_for_d.append(k)
        if len(self._k_for_d) < int(self.config.smooth_d):
            self._prev_k = k
            self._bar_index += 1
            return None
        d_values = list(self._k_for_d)[-int(self.config.smooth_d) :]
        d = sum(d_values) / len(d_values)

        stoch_cross_up = (
            self._prev_k is not None
            and self._prev_d is not None
            and crossed_over(self._prev_k, self._prev_d, k, d)
        )
        stoch_cross_down = (
            self._prev_k is not None
            and self._prev_d is not None
            and crossed_under(self._prev_k, self._prev_d, k, d)
        )

        self._k_series.append(k)
        if len(self._k_series) == 3:
            left, middle, right = list(self._k_series)
            if middle < left and middle < right:
                self._pivot_lows.append((self._bar_index - 1, middle))
            if middle > left and middle > right:
                self._pivot_highs.append((self._bar_index - 1, middle))

        recent_k_low, previous_k_low = self._pivot_pair(self._pivot_lows)
        recent_k_high, previous_k_high = self._pivot_pair(self._pivot_highs)

        atr_val = float(self._atr.value) * float(self.config.atr_multiplier)
        atr_up = atr_val + high
        atr_down = low - atr_val

        self._prev_k = k
        self._prev_d = d
        self._bar_index += 1

        if not trade:
            return None

        return _BarState(
            k=k,
            d=d,
            close=close,
            ema_fast=float(self._ema_fast.value),
            ema_slow=float(self._ema_slow.value),
            atr_down=atr_down,
            atr_up=atr_up,
            long_armed_prev=long_armed_prev,
            short_armed_prev=short_armed_prev,
            recent_k_low=recent_k_low,
            previous_k_low=previous_k_low,
            recent_k_high=recent_k_high,
            previous_k_high=previous_k_high,
            stoch_cross_up=stoch_cross_up,
            stoch_cross_down=stoch_cross_down,
        )

    def _raw_stochastic(self) -> float | None:
        if len(self._rsi_hist) < int(self.config.stochastic_length):
            return None
        window = list(self._rsi_hist)[-int(self.config.stochastic_length) :]
        lowest, highest = min(window), max(window)
        if highest == lowest:
            return 50.0
        return 100.0 * (window[-1] - lowest) / (highest - lowest)

    def _smooth_raw_k(self) -> float | None:
        if len(self._raw_stoch_hist) < int(self.config.smooth_k):
            return None
        values = list(self._raw_stoch_hist)[-int(self.config.smooth_k) :]
        return sum(values) / len(values)

    @staticmethod
    def _pivot_pair(pivots: deque[tuple[int, float]]) -> tuple[float | None, float | None]:
        if not pivots:
            return None, None
        recent = pivots[-1][1]
        previous = pivots[-2][1] if len(pivots) >= 2 else None
        return recent, previous

    def _bracket_hit(self, bar: Bar, *, is_long: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            if self._long_sl <= 0.0 or self._long_tp <= 0.0:
                # No recorded bracket (e.g. after a restart): exit rather than hold unprotected.
                return True
            return low <= self._long_sl or high >= self._long_tp
        if self._short_sl <= 0.0 or self._short_tp <= 0.0:
            return True
        return high >= self._short_sl or low <= self._short_tp

    def _clear_brackets(self) -> None:
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._atr.reset()
        self.rsi.reset()
        self._rsi_hist.clear()
        self._raw_stoch_hist.clear()
        self._k_for_d.clear()
        self._k_series.clear()
        self._pivot_lows.clear()
        self._pivot_highs.clear()
        self._prev_k = None
        self._prev_d = None
        self._long_armed = False
        self._short_armed = False
        self._clear_brackets()
        self._bar_index = 0
        self._exit_pending = False
        self._deferred_entry = None
