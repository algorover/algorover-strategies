from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    seq = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(v * w for v, w in zip(seq, weights)) / denom


class _FastQqe:
    def __init__(self, rsi_len: int, smooth: int, qqe_factor: float) -> None:
        self._wilders = rsi_len * 2 - 1
        self._qqe_factor = qqe_factor
        self._rsi = RelativeStrengthIndex(rsi_len, ma_type=MovingAverageType.WILDER)
        self._rs_index_ema = ExponentialMovingAverage(smooth)
        self._atr_rsi_ema = ExponentialMovingAverage(self._wilders)
        self._ma_atr_ema = ExponentialMovingAverage(self._wilders)
        self._prev_rs_index: float | None = None
        self._long_band: float | None = None
        self._short_band: float | None = None
        self._trend = 1
        self.rs_index: float | None = None
        self.fast_tl: float | None = None
        self._initialized = False

    def update(self, close: float) -> bool:
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return False
        self._rs_index_ema.update_raw(float(self._rsi.value))
        if not self._rs_index_ema.initialized:
            return False
        rs_index = float(self._rs_index_ema.value)
        if self._prev_rs_index is None:
            self._prev_rs_index = rs_index
            self.rs_index = rs_index
            return False
        atr_rsi = abs(self._prev_rs_index - rs_index)
        self._atr_rsi_ema.update_raw(atr_rsi)
        if not self._atr_rsi_ema.initialized:
            self._prev_rs_index = rs_index
            self.rs_index = rs_index
            return False
        self._ma_atr_ema.update_raw(float(self._atr_rsi_ema.value))
        if not self._ma_atr_ema.initialized:
            self._prev_rs_index = rs_index
            self.rs_index = rs_index
            return False
        delta = float(self._ma_atr_ema.value) * self._qqe_factor
        new_short = rs_index + delta
        new_long = rs_index - delta
        prev_long = self._long_band
        prev_short = self._short_band
        if prev_long is not None and self._prev_rs_index > prev_long and rs_index > prev_long:
            long_band = max(prev_long, new_long)
        else:
            long_band = new_long
        if prev_short is not None and self._prev_rs_index < prev_short and rs_index < prev_short:
            short_band = min(prev_short, new_short)
        else:
            short_band = new_short
        if prev_short is not None and _crossed_over(self._prev_rs_index, prev_short, rs_index, prev_short):
            self._trend = 1
        elif prev_long is not None and _crossed_over(prev_long, self._prev_rs_index, prev_long, rs_index):
            self._trend = -1
        self._long_band = long_band
        self._short_band = short_band
        self._prev_rs_index = rs_index
        self.rs_index = rs_index
        self.fast_tl = long_band if self._trend == 1 else short_band
        self._initialized = True
        return True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._rsi.reset()
        self._rs_index_ema.reset()
        self._atr_rsi_ema.reset()
        self._ma_atr_ema.reset()
        self._prev_rs_index = None
        self._long_band = None
        self._short_band = None
        self._trend = 1
        self.rs_index = None
        self.fast_tl = None
        self._initialized = False


STRATEGY_SLUG = "hull-qqe-vo-swing-bracket"


class HullQqeVoSwingBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_length: PositiveInt = 60
    hull_length_multiplier: PositiveInt = 3
    rsi_length: PositiveInt = 6
    rsi_smoothing: PositiveInt = 5
    qqe_factor: PositiveFloat = 3.0
    qqe2_factor: PositiveFloat = 1.61
    qqe_threshold: PositiveFloat = 3.0
    bb_length: PositiveInt = 50
    bb_multiplier: PositiveFloat = 0.35
    vo_short_length: PositiveInt = 5
    vo_long_length: PositiveInt = 10
    swing_high_length: PositiveInt = 7
    swing_low_length: PositiveInt = 7
    risk_reward_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HullQqeVoSwingBracket(Strategy):
    """Hull trend + dual QQE MOD + volume oscillator swing bracket.

    FMZ index 3672 (Bitcoin-Trading-Strategy-Based-on-Quantitative-Indicators.md).
    Long on rising-edge dual QQE green bars with Hull uptrend and positive volume
    oscillator; swing-low/high risk bracket with R:R take-profit. Source period 1h.
    Review 2026-08-17: HMA uses rolling ``2*WMA(n/2)-WMA(n)`` then ``WMA(sqrt(n))``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries require a flat account (no reversal order). The
    swing bracket is anchored on the actual average entry price (``avg_px_open``) and is
    checked on every completed bar, including before indicator warm-up; a hit latches
    (cancel open orders, keep closing reduce-only) until flat with nothing pending. A
    position without a recorded swing risk (e.g. after a restart) or without a strategy
    position record cannot rebuild its swing distance and is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    restart-safe bracket.
    """

    def __init__(self, config: HullQqeVoSwingBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hull_len = int(config.hull_length) * int(config.hull_length_multiplier)
        self._hull_period = hull_len
        self._hull_sqrt = max(1, round(math.sqrt(hull_len)))
        self._closes: deque[float] = deque(maxlen=max(hull_len * 2, hull_len + 8))
        self._hull_raw: deque[float] = deque(maxlen=max(hull_len, self._hull_sqrt + 2))
        self._hull_hist: deque[float] = deque(maxlen=3)
        self._qqe1 = _FastQqe(int(config.rsi_length), int(config.rsi_smoothing), float(config.qqe_factor))
        self._qqe2 = _FastQqe(int(config.rsi_length), int(config.rsi_smoothing), float(config.qqe2_factor))
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._bb_dev_hist: deque[float] = deque(maxlen=int(config.bb_length))
        self._vo_short = ExponentialMovingAverage(int(config.vo_short_length))
        self._vo_long = ExponentialMovingAverage(int(config.vo_long_length))
        self._highs: deque[float] = deque(maxlen=int(config.swing_high_length))
        self._lows: deque[float] = deque(maxlen=int(config.swing_low_length))
        self._prev_green1 = False
        self._prev_green2 = False
        self._prev_red1 = False
        self._prev_red2 = False
        self._risk_long: float | None = None
        self._risk_short: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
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
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long):
            self._latch_exit(True)
            return
        if state is None:
            return

        if self._has_pending():
            return
        if not is_long and not is_short and state["long_entry"]:
            swing_low = state["swing_low"]
            self._risk_long = (close - swing_low) / close if close > 0 else None
            self._enter(OrderSide.BUY, close)
        elif not is_long and not is_short and state["short_entry"]:
            swing_high = state["swing_high"]
            self._risk_short = (swing_high - close) / close if close > 0 else None
            self._enter(OrderSide.SELL, close)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Swing bracket from the actual average entry; True also when it cannot be rebuilt."""
        entry = self._avg_entry()
        risk = self._risk_long if is_long else self._risk_short
        if entry is None or entry <= 0.0 or risk is None:
            # No strategy position record or no recorded swing risk (restart): exit.
            return True
        rr = float(self.config.risk_reward_ratio)
        if is_long:
            self._stop_price = entry * (1.0 - risk)
            self._take_profit_price = entry * (1.0 + rr * risk)
            return low <= self._stop_price or high >= self._take_profit_price
        self._stop_price = entry * (1.0 + risk)
        self._take_profit_price = entry * (1.0 - rr * risk)
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        hull = self._compute_hull()
        if hull is None:
            return None
        self._hull_hist.append(hull)
        if len(self._hull_hist) < 3:
            return None
        hull_vals = list(self._hull_hist)
        m_hull = hull_vals[-1]
        s_hull = hull_vals[-3]
        if not self._qqe1.update(close) or not self._qqe2.update(close):
            return None
        rs1 = self._qqe1.rs_index
        rs2 = self._qqe2.rs_index
        tl1 = self._qqe1.fast_tl
        if rs1 is None or rs2 is None or tl1 is None:
            return None
        tl_centered = tl1 - 50.0
        self._bb_basis.update_raw(tl_centered)
        self._bb_dev_hist.append(tl_centered)
        if not self._bb_basis.initialized or len(self._bb_dev_hist) < int(self.config.bb_length):
            return None
        basis = float(self._bb_basis.value)
        dev_vals = list(self._bb_dev_hist)
        mean = sum(dev_vals) / len(dev_vals)
        variance = sum((x - mean) ** 2 for x in dev_vals) / len(dev_vals)
        stdev = math.sqrt(variance)
        upper = basis + float(self.config.bb_multiplier) * stdev
        green2 = rs1 - 50.0 > upper
        red2 = rs1 - 50.0 < basis - float(self.config.bb_multiplier) * stdev
        thresh = float(self.config.qqe_threshold)
        green1 = rs2 - 50.0 > thresh
        red1 = rs2 - 50.0 < -thresh
        self._vo_short.update_raw(bar.volume.as_double())
        self._vo_long.update_raw(bar.volume.as_double())
        if not self._vo_short.initialized or not self._vo_long.initialized:
            return None
        vo_long = float(self._vo_long.value)
        osc = 0.0 if vo_long == 0.0 else 100.0 * (float(self._vo_short.value) - vo_long) / vo_long
        swing_high = max(self._highs) if len(self._highs) == int(self.config.swing_high_length) else high
        swing_low = min(self._lows) if len(self._lows) == int(self.config.swing_low_length) else low
        long_entry = False
        short_entry = False
        if trade:
            long_entry = (
                close > m_hull
                and hull_vals[-1] > hull_vals[-3]
                and osc > 0.0
                and green1
                and green2
                and not self._prev_green1
                and not self._prev_green2
            )
            short_entry = (
                close < s_hull
                and hull_vals[-1] < hull_vals[-3]
                and osc > 0.0
                and red1
                and red2
                and not self._prev_red1
                and not self._prev_red2
            )
        self._prev_green1 = green1
        self._prev_green2 = green2
        self._prev_red1 = red1
        self._prev_red2 = red2
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "swing_high": swing_high,
            "swing_low": swing_low,
        }

    def _compute_hull(self) -> float | None:
        period = self._hull_period
        half = max(1, period // 2)
        sqrt_p = self._hull_sqrt
        wma_half = _wma(self._closes, half)
        wma_full = _wma(self._closes, period)
        if wma_half is None or wma_full is None:
            return None
        self._hull_raw.append(2.0 * wma_half - wma_full)
        return _wma(self._hull_raw, sqrt_p)

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _clear_bracket(self) -> None:
        self._risk_long = None
        self._risk_short = None
        self._stop_price = None
        self._take_profit_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._hull_raw.clear()
        self._hull_hist.clear()
        self._qqe1.reset()
        self._qqe2.reset()
        self._bb_basis.reset()
        self._bb_dev_hist.clear()
        self._vo_short.reset()
        self._vo_long.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_green1 = False
        self._prev_green2 = False
        self._prev_red1 = False
        self._prev_red2 = False
        self._clear_bracket()
        self._exit_pending = False
