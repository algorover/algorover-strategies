from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-directional-trailing-stop-ma-trend"


def _crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    return previous_a <= previous_b and a > b


def _crossed_under(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    return previous_a >= previous_b and a < b


def _stop_prices(
    *,
    side: str,
    entry: float,
    atr: float,
    extreme: float,
    stop_loss_type: str,
    atr_multiplier: float,
    percent: float,
    reward_ratio: float,
) -> tuple[float, float]:
    """Return the fixed stop and target captured on the signal bar."""
    if stop_loss_type == "ATR":
        stop = entry - atr_multiplier * atr if side == "long" else entry + atr_multiplier * atr
    elif stop_loss_type == "Percent":
        scale = 1.0 - percent / 100.0 if side == "long" else 1.0 + percent / 100.0
        stop = entry * scale
    elif stop_loss_type == "Previous LL / HH":
        stop = extreme
    else:
        raise ValueError(f"Unsupported stop_loss_type: {stop_loss_type}")
    risk = abs(entry - stop)
    target = entry + reward_ratio * risk if side == "long" else entry - reward_ratio * risk
    return stop, target


class _Rsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            return 100.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class _Ema:
    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return None
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _Qqe:
    def __init__(self, rsi_period: int, smoothing: int, factor: float) -> None:
        self.rsi = _Rsi(rsi_period)
        self.rsi_ema = _Ema(smoothing)
        wilders_period = rsi_period * 2 - 1
        self.atr_ema = _Ema(wilders_period)
        self.dar_ema = _Ema(wilders_period)
        self.factor = factor
        self.previous_rsi_ma: float | None = None
        self.long_band: float | None = None
        self.short_band: float | None = None
        self.trend = 1

    def update(self, source: float) -> tuple[float, float] | None:
        rsi_ma = self.rsi_ema.update(self.rsi.update(source))
        if rsi_ma is None:
            return None
        delta = None if self.previous_rsi_ma is None else abs(rsi_ma - self.previous_rsi_ma)
        dar_value = self.dar_ema.update(self.atr_ema.update(delta))
        previous_rsi = self.previous_rsi_ma
        self.previous_rsi_ma = rsi_ma
        if dar_value is None or previous_rsi is None:
            return None
        dar = dar_value * self.factor
        new_long = rsi_ma - dar
        new_short = rsi_ma + dar
        previous_long = self.long_band
        previous_short = self.short_band
        if previous_long is None or not (previous_rsi > previous_long and rsi_ma > previous_long):
            self.long_band = new_long
        else:
            self.long_band = max(previous_long, new_long)
        if previous_short is None or not (previous_rsi < previous_short and rsi_ma < previous_short):
            self.short_band = new_short
        else:
            self.short_band = min(previous_short, new_short)
        if previous_short is not None and _crossed_over(previous_rsi, previous_short, rsi_ma, previous_short):
            self.trend = 1
        elif previous_long is not None and _crossed_under(previous_rsi, previous_long, rsi_ma, previous_long):
            self.trend = -1
        trend_line = self.long_band if self.trend == 1 else self.short_band
        return rsi_ma, trend_line


class DualDirectionalTrailingStopMaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_filter_enabled: bool = False
    atr_filter_length: PositiveInt = 9
    atr_filter_sma_length: PositiveInt = 27
    ema_filter_enabled: bool = False
    ema_filter_length: PositiveInt = 122
    adx_filter_enabled: bool = False
    dmi_filter_enabled: bool = False
    adx_length: PositiveInt = 18
    adx_threshold: PositiveFloat = 36.0
    supertrend_atr_length: PositiveInt = 21
    supertrend_factor: PositiveFloat = 8.0
    baseline_length: PositiveInt = 30
    baseline_channel_multiplier: PositiveFloat = 0.2
    qqe_rsi_length: PositiveInt = 11
    qqe_rsi_smoothing: PositiveInt = 9
    qqe_factor: PositiveFloat = 4.0
    qqe_bollinger_length: PositiveInt = 42
    qqe_bollinger_multiplier: PositiveFloat = 0.27
    qqe2_rsi_length: PositiveInt = 6
    qqe2_rsi_smoothing: PositiveInt = 5
    qqe2_factor: PositiveFloat = 1.61
    qqe2_threshold: PositiveFloat = 3.0
    stop_loss_enabled: bool = True
    trailing_stop_enabled: bool = False
    stop_loss_type: str = "ATR"
    stop_atr_length: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 3.0
    stop_percent: PositiveFloat = 3.0
    stop_lookback: PositiveInt = 30
    take_profit_enabled: bool = True
    reward_ratio: PositiveFloat = 1.8
    take_profit_quantity_pct: PositiveFloat = 50.0
    risk_management_enabled: bool = True
    risk_per_trade_pct: PositiveFloat = 3.0
    long_enabled: bool = True
    short_enabled: bool = True
    max_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualDirectionalTrailingStopMaTrend(Strategy):
    """SuperTrend reversal strategy confirmed by SSL and dual QQE signals.

    FMZ strategy 443240 uses one-minute bars. Entries require a same-bar
    SuperTrend reversal, Keltner baseline breakout, and matching QQE state.
    The initial ATR stop and partial reward target are frozen at entry; the
    stop only ratchets when the optional trailing mode is enabled.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. The source risk-per-trade sizing survives
    as a bounded ``strategy_size_multiplier`` in ``[0, 1]``: the risk-based
    fraction ``risk_per_trade_pct / stop distance`` is capped at ``order_fraction``.
    Opposite reversals close reduce-only first and the new entry is deferred to
    ``on_position_closed`` once flat with no pending orders. Stop exits latch
    (cancel open orders, keep closing reduce-only) until flat with nothing pending.
    The added ``max_loss_pct`` backstop (not in the source) closes on a completed
    bar that breaches that percentage from the actual average entry price, so a
    loss exit remains even when ``stop_loss_enabled`` is false.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, bounded risk
    multiplier, close-then-open reversal, max_loss_pct backstop and exit latch.
    """

    def __init__(self, config: DualDirectionalTrailingStopMaTrendConfig) -> None:
        super().__init__(config)
        if config.stop_loss_type not in {"ATR", "Percent", "Previous LL / HH"}:
            raise ValueError(f"Unsupported stop_loss_type: {config.stop_loss_type}")
        if config.take_profit_quantity_pct > 100.0:
            raise ValueError("take_profit_quantity_pct must be <= 100")
        if config.risk_per_trade_pct > 100.0:
            raise ValueError("risk_per_trade_pct must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.max_loss_pct < 100:
            raise ValueError("max_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._baseline = ExponentialMovingAverage(int(config.baseline_length))
        self._range_ema = ExponentialMovingAverage(int(config.baseline_length))
        self._ema_filter = ExponentialMovingAverage(int(config.ema_filter_length))
        self._st_atr = AverageTrueRange(
            int(config.supertrend_atr_length), ma_type=MovingAverageType.WILDER
        )
        self._stop_atr = AverageTrueRange(int(config.stop_atr_length), ma_type=MovingAverageType.WILDER)
        self._filter_atr = AverageTrueRange(
            int(config.atr_filter_length), ma_type=MovingAverageType.WILDER
        )
        self._filter_atr_values: deque[float] = deque(maxlen=int(config.atr_filter_sma_length))
        self._qqe = _Qqe(int(config.qqe_rsi_length), int(config.qqe_rsi_smoothing), float(config.qqe_factor))
        self._qqe2 = _Qqe(int(config.qqe2_rsi_length), int(config.qqe2_rsi_smoothing), float(config.qqe2_factor))
        self._qqe_lines: deque[float] = deque(maxlen=int(config.qqe_bollinger_length))
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._previous_close: float | None = None
        self._supertrend_upper: float | None = None
        self._supertrend_lower: float | None = None
        self._supertrend_line: float | None = None
        self._supertrend_direction: int | None = None
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._dx_values: deque[float] = deque(maxlen=int(config.adx_length))
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._pending_stop: float | None = None
        self._pending_target: float | None = None
        self._entry_atr: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._take_profit_executed = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._size_multiplier = 1.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signals is None:
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        backstop_hit = in_position and self._backstop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or backstop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        closing = False
        if in_position:
            self._activate_pending_protection()
            if self._manage_position(bar, is_long=is_long):
                return
            opposite_reversal = signals["short_reversal"] if is_long else signals["long_reversal"]
            if opposite_reversal:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._clear_protection()
                closing = True
                is_long = is_short = False
        if signals["long_entry"] and not is_long:
            side, label = OrderSide.BUY, "long"
        elif signals["short_entry"] and not is_short:
            side, label = OrderSide.SELL, "short"
        else:
            return
        self._prepare_entry(label, bar)
        if closing or is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            if not closing:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._deferred_entry = (side, bar.close.as_double())
            return
        self._enter(side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            self._clear_protection()
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_protection()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _backstop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.max_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_close = self._previous_close
        self._previous_close = close
        self._lows.append(low)
        self._highs.append(high)
        self._baseline.update_raw(close)
        true_range = high - low if previous_close is None else max(high - low, abs(high - previous_close), abs(low - previous_close))
        self._range_ema.update_raw(true_range)
        self._ema_filter.update_raw(close)
        self._st_atr.update_raw(high, low, close)
        self._stop_atr.update_raw(high, low, close)
        self._filter_atr.update_raw(high, low, close)
        if self._filter_atr.initialized:
            self._filter_atr_values.append(float(self._filter_atr.value))
        qqe = self._qqe.update(low)
        qqe2 = self._qqe2.update(close)
        previous_direction = self._supertrend_direction
        self._update_supertrend(high, low, close, previous_close)
        adx, plus_di, minus_di = self._update_adx(high, low, previous_close)
        required = (self._baseline, self._range_ema, self._st_atr, self._stop_atr)
        if previous_direction is None or qqe is None or qqe2 is None or not all(x.initialized for x in required):
            return None
        qqe_rsi, qqe_line = qqe
        qqe2_rsi, _ = qqe2
        self._qqe_lines.append(qqe_line - 50.0)
        bb_length = int(self.config.qqe_bollinger_length)
        if len(self._qqe_lines) < bb_length:
            return None
        values = list(self._qqe_lines)
        basis = sum(values) / bb_length
        deviation = sqrt(sum((value - basis) ** 2 for value in values) / bb_length)
        upper = basis + float(self.config.qqe_bollinger_multiplier) * deviation
        lower = basis - float(self.config.qqe_bollinger_multiplier) * deviation
        green = qqe2_rsi - 50.0 > float(self.config.qqe2_threshold) and qqe_rsi - 50.0 > upper
        red = qqe2_rsi - 50.0 < -float(self.config.qqe2_threshold) and qqe_rsi - 50.0 < lower
        baseline = float(self._baseline.value)
        channel = float(self._range_ema.value) * float(self.config.baseline_channel_multiplier)
        long_reversal = previous_direction >= 0 and self._supertrend_direction <= 0
        short_reversal = previous_direction <= 0 and self._supertrend_direction >= 0
        atr_filter = (
            len(self._filter_atr_values) == int(self.config.atr_filter_sma_length)
            and float(self._filter_atr.value) >= sum(self._filter_atr_values) / len(self._filter_atr_values)
        )
        long_filters = (
            (not self.config.atr_filter_enabled or atr_filter)
            and (not self.config.ema_filter_enabled or close >= float(self._ema_filter.value))
            and (not self.config.adx_filter_enabled or (adx is not None and adx > float(self.config.adx_threshold)))
            and (not self.config.dmi_filter_enabled or (plus_di is not None and minus_di is not None and plus_di >= minus_di))
        )
        short_filters = (
            (not self.config.atr_filter_enabled or atr_filter)
            and (not self.config.ema_filter_enabled or close <= float(self._ema_filter.value))
            and (not self.config.adx_filter_enabled or (adx is not None and adx > float(self.config.adx_threshold)))
            and (not self.config.dmi_filter_enabled or (plus_di is not None and minus_di is not None and plus_di <= minus_di))
        )
        return {
            "long_reversal": long_reversal,
            "short_reversal": short_reversal,
            "long_entry": bool(self.config.long_enabled and long_reversal and close > baseline + channel and green and long_filters),
            "short_entry": bool(self.config.short_enabled and short_reversal and close < baseline - channel and red and short_filters),
        }

    def _update_supertrend(
        self, high: float, low: float, close: float, previous_close: float | None
    ) -> None:
        if not self._st_atr.initialized:
            return
        midpoint = (high + low) / 2.0
        distance = float(self.config.supertrend_factor) * float(self._st_atr.value)
        basic_upper = midpoint + distance
        basic_lower = midpoint - distance
        previous_upper = self._supertrend_upper
        previous_lower = self._supertrend_lower
        upper = basic_upper if previous_upper is None or previous_close is None or previous_close > previous_upper else min(basic_upper, previous_upper)
        lower = basic_lower if previous_lower is None or previous_close is None or previous_close < previous_lower else max(basic_lower, previous_lower)
        if self._supertrend_direction is None or previous_upper is None:
            direction = 1
        elif self._supertrend_line == previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self._supertrend_upper = upper
        self._supertrend_lower = lower
        self._supertrend_direction = direction
        self._supertrend_line = lower if direction < 0 else upper

    def _update_adx(
        self, high: float, low: float, previous_close: float | None
    ) -> tuple[float | None, float | None, float | None]:
        previous_high = self._previous_high
        previous_low = self._previous_low
        self._previous_high = high
        self._previous_low = low
        if previous_high is None or previous_low is None or previous_close is None:
            return None, None, None
        up = high - previous_high
        down = previous_low - low
        plus_dm = max(up, 0.0) if up > down else 0.0
        minus_dm = max(down, 0.0) if down > up else 0.0
        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        length = int(self.config.adx_length)
        self._smoothed_tr = self._smoothed_tr - self._smoothed_tr / length + true_range
        self._smoothed_plus = self._smoothed_plus - self._smoothed_plus / length + plus_dm
        self._smoothed_minus = self._smoothed_minus - self._smoothed_minus / length + minus_dm
        if self._smoothed_tr == 0.0:
            return None, None, None
        plus_di = 100.0 * self._smoothed_plus / self._smoothed_tr
        minus_di = 100.0 * self._smoothed_minus / self._smoothed_tr
        denominator = plus_di + minus_di
        dx = 0.0 if denominator == 0.0 else 100.0 * abs(plus_di - minus_di) / denominator
        self._dx_values.append(dx)
        adx = sum(self._dx_values) / length if len(self._dx_values) == length else None
        return adx, plus_di, minus_di

    def _prepare_entry(self, side: str, bar: Bar) -> None:
        entry = bar.close.as_double()
        atr = float(self._stop_atr.value)
        extreme = min(self._lows) if side == "long" else max(self._highs)
        stop, target = _stop_prices(
            side=side,
            entry=entry,
            atr=atr,
            extreme=extreme,
            stop_loss_type=self.config.stop_loss_type,
            atr_multiplier=float(self.config.stop_atr_multiplier),
            percent=float(self.config.stop_percent),
            reward_ratio=float(self.config.reward_ratio),
        )
        self._pending_stop = stop
        self._pending_target = target
        self._entry_atr = atr

    def _activate_pending_protection(self) -> None:
        if self._stop_price is None and self._pending_stop is not None:
            self._stop_price = self._pending_stop
            self._target_price = self._pending_target
            self._pending_stop = None
            self._pending_target = None

    def _manage_position(self, bar: Bar, *, is_long: bool) -> bool:
        if not self.config.stop_loss_enabled or self._stop_price is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self.config.trailing_stop_enabled and self._entry_atr is not None:
            if self.config.stop_loss_type == "ATR":
                distance = float(self.config.stop_atr_multiplier) * self._entry_atr
                candidate = high - distance if is_long else low + distance
            elif self.config.stop_loss_type == "Percent":
                percent = float(self.config.stop_percent) / 100.0
                candidate = high * (1.0 - percent) if is_long else low * (1.0 + percent)
            else:
                candidate = self._stop_price
            self._stop_price = max(self._stop_price, candidate) if is_long else min(self._stop_price, candidate)
        stop_hit = low <= self._stop_price if is_long else high >= self._stop_price
        if stop_hit:
            self._latch_exit(True)
            return True
        target_hit = (
            self.config.take_profit_enabled
            and not self._take_profit_executed
            and self._target_price is not None
            and (high >= self._target_price if is_long else low <= self._target_price)
        )
        if target_hit:
            self._take_profit_executed = True
            self._reduce_position(is_long=is_long)
        return False

    def _reduce_position(self, *, is_long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        fraction = float(self.config.take_profit_quantity_pct) / 100.0
        raw = abs(position.quantity.as_double()) * fraction
        try:
            quantity = self.instrument.make_qty(raw, round_down=True) if self.instrument else None
        except ValueError:
            quantity = None
        if quantity is not None and quantity.as_double() > 0.0:
            side = OrderSide.SELL if is_long else OrderSide.BUY
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                    reduce_only=True,
                )
            )

    def _enter(self, side: OrderSide, price: float) -> None:
        multiplier = self._risk_multiplier(price)
        if multiplier is None:
            self._clear_protection()
            return
        self._size_multiplier = multiplier
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                )
            )

    def _risk_multiplier(self, price: float) -> float | None:
        """Bounded source risk sizing: risk fraction capped at order_fraction."""
        if price <= 0.0 or self._pending_stop is None:
            return None
        if not self.config.risk_management_enabled:
            return 1.0
        expected_risk = abs(price - self._pending_stop) / price
        if expected_risk <= 0.0:
            return None
        risk_fraction = (float(self.config.risk_per_trade_pct) / 100.0) / expected_risk
        return min(1.0, risk_fraction / float(self.config.order_fraction))

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        multiplier = float(getattr(self, "_size_multiplier", 1.0))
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
                strategy_size_multiplier=multiplier,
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
                     "strategy_size_multiplier": multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_protection(self) -> None:
        self._pending_stop = None
        self._pending_target = None
        self._entry_atr = None
        self._stop_price = None
        self._target_price = None
        self._take_profit_executed = False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._filter_atr_values.clear()
        self._qqe_lines.clear()
        self._lows.clear()
        self._highs.clear()
        self._clear_protection()
        self._exit_pending = False
        self._deferred_entry = None
        self._size_multiplier = 1.0
