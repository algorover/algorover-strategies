from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sgb-multi-indicator-combo"



def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _RsiSeries:
    def __init__(self, length: int) -> None:
        self._up = _WilderRma(length)
        self._down = _WilderRma(length)
        self._prev: float | None = None
        self.value: float | None = None
        self._prev_value: float | None = None

    def update(self, src: float) -> float | None:
        if self._prev is None:
            self._prev = src
            return None
        change = src - self._prev
        self._prev = src
        up = self._up.update(max(change, 0.0))
        down = self._down.update(-min(change, 0.0))
        if up is None or down is None:
            return None
        self._prev_value = self.value
        if down == 0.0:
            self.value = 100.0
        elif up == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + up / down)
        return self.value

    def crossover(self, level: float) -> bool:
        if self.value is None or self._prev_value is None:
            return False
        return crossed_over(self._prev_value, level, self.value, level)

    def crossunder(self, level: float) -> bool:
        if self.value is None or self._prev_value is None:
            return False
        return crossed_under(self._prev_value, level, self.value, level)


class _RsiLow(_RsiSeries):
    pass


class _RmiMomentum:
    def __init__(self, length: int, momentum: int) -> None:
        self._length = length
        self._momentum = momentum
        self._closes: deque[float] = deque(maxlen=momentum + 1)
        self._up_ema: float | None = None
        self._dn_ema: float | None = None
        self.value: float | None = None
        self._prev_value: float | None = None

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) <= self._momentum:
            return None
        close_m = self._closes[0]
        up = max(close - close_m, 0.0)
        dn = max(close_m - close, 0.0)
        self._up_ema = ema_next(self._up_ema, up, self._length)
        self._dn_ema = ema_next(self._dn_ema, dn, self._length)
        if self._up_ema is None or self._dn_ema is None:
            return None
        if self._dn_ema == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self._up_ema / self._dn_ema)
        return self.value

    def crossover(self, level: float) -> bool:
        if self.value is None or self._prev_value is None:
            return False
        return crossed_over(self._prev_value, level, self.value, level)

    def crossunder(self, level: float) -> bool:
        if self.value is None or self._prev_value is None:
            return False
        return crossed_under(self._prev_value, level, self.value, level)

    def finalize_bar(self) -> None:
        self._prev_value = self.value


class _EhlersCloudKama:
    """Pine Ehlers ``computeAlpha`` chain ending in ``kama > kama[1]`` cloud filter."""

    _PI = 2 * math.asin(1)

    def __init__(self, length: int) -> None:
        self.length = length
        self._src_hist: deque[float] = deque(maxlen=10)
        self._smooth_hist: deque[float] = deque(maxlen=10)
        self._detrender_hist: deque[float] = deque(maxlen=10)
        self._i1_hist: deque[float] = deque(maxlen=10)
        self._q1_hist: deque[float] = deque(maxlen=10)
        self._abs_changes: deque[float] = deque(maxlen=length)
        self._mesa_period = 0.0
        self._i2 = 0.0
        self._q2 = 0.0
        self._re = 0.0
        self._im = 0.0
        self._phase = 0.0
        self._mama = 0.0
        self._fama = 0.0
        self._kama: float | None = None
        self._prev_kama: float | None = None

    @staticmethod
    def _nz(value: float) -> float:
        return 0.0 if math.isnan(value) else value

    @staticmethod
    def _lag(series: deque[float], offset: int) -> float:
        if len(series) <= offset:
            return 0.0
        return series[-(offset + 1)]

    def _hilbert(self, series: deque[float]) -> float:
        return (
            0.0962 * self._lag(series, 0)
            + 0.5769 * self._nz(self._lag(series, 2))
            - 0.5769 * self._nz(self._lag(series, 4))
            - 0.0962 * self._nz(self._lag(series, 6))
        )

    def _compute_alpha(self, src: float, fast_limit: float, slow_limit: float) -> tuple[float, float]:
        smooth = (
            4 * src
            + 3 * self._nz(self._lag(self._src_hist, 1))
            + 2 * self._nz(self._lag(self._src_hist, 2))
            + self._nz(self._lag(self._src_hist, 3))
        ) / 10.0
        self._smooth_hist.append(smooth)
        mesa_period_mult = 0.075 * self._nz(self._mesa_period) + 0.54
        detrender = self._hilbert(self._smooth_hist) * mesa_period_mult
        self._detrender_hist.append(detrender)
        i1 = self._nz(self._lag(self._detrender_hist, 3))
        q1 = self._hilbert(self._detrender_hist) * mesa_period_mult
        self._i1_hist.append(i1)
        self._q1_hist.append(q1)
        j_i = self._hilbert(self._i1_hist) * mesa_period_mult
        j_q = self._hilbert(self._q1_hist) * mesa_period_mult
        i2 = i1 - j_q
        q2 = q1 + j_i
        i2 = 0.2 * i2 + 0.8 * self._nz(self._i2)
        q2 = 0.2 * q2 + 0.8 * self._nz(self._q2)
        re = i2 * self._nz(self._i2) + q2 * self._nz(self._q2)
        im = i2 * self._nz(self._q2) - q2 * self._nz(self._i2)
        re = 0.2 * re + 0.8 * self._nz(self._re)
        im = 0.2 * im + 0.8 * self._nz(self._im)
        mesa_period = self._mesa_period
        if re != 0.0 and im != 0.0:
            mesa_period = 2 * self._PI / math.atan(im / re)
        prev_mesa = self._nz(self._mesa_period)
        if mesa_period > 1.5 * prev_mesa:
            mesa_period = 1.5 * prev_mesa
        if mesa_period < 0.67 * prev_mesa:
            mesa_period = 0.67 * prev_mesa
        if mesa_period < 6:
            mesa_period = 6
        if mesa_period > 50:
            mesa_period = 50
        mesa_period = 0.2 * mesa_period + 0.8 * prev_mesa
        phase = 180 / self._PI * math.atan(q1 / i1) if i1 != 0.0 else 0.0
        delta_phase = self._nz(self._phase) - phase
        if delta_phase < 1:
            delta_phase = 1
        alpha = fast_limit / delta_phase
        if alpha < slow_limit:
            alpha = slow_limit
        self._mesa_period = mesa_period
        self._i2 = i2
        self._q2 = q2
        self._re = re
        self._im = im
        self._phase = phase
        return alpha, alpha / 2.0

    def update(self, src: float) -> tuple[bool, bool] | None:
        prev_src = self._src_hist[-1] if self._src_hist else None
        self._src_hist.append(src)
        if prev_src is not None:
            self._abs_changes.append(abs(src - prev_src))
        if len(self._src_hist) <= self.length or len(self._abs_changes) < self.length:
            return None
        hist = list(self._src_hist)
        change_len = abs(src - hist[-(self.length + 1)])
        change_sum = sum(self._abs_changes)
        er = change_len / change_sum if change_sum > 0.0 else 0.0
        alpha_fast, alpha_slow = self._compute_alpha(src, er, er * 0.1)
        self._mama = alpha_fast * src + (1.0 - alpha_fast) * self._nz(self._mama)
        self._fama = alpha_slow * self._mama + (1.0 - alpha_slow) * self._nz(self._fama)
        alpha = (er * (alpha_slow - alpha_fast) + alpha_fast) ** 2
        prev_kama = self._kama if self._kama is not None else src
        self._prev_kama = self._kama
        self._kama = alpha * src + (1.0 - alpha) * prev_kama
        if self._prev_kama is None:
            return None
        assert self._kama is not None
        return self._kama > self._prev_kama, self._kama < self._prev_kama


class SgbMultiIndicatorComboConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 38
    adx_threshold: PositiveFloat = 23.0
    volume_mult: PositiveFloat = 1.2
    volume_length: PositiveInt = 35
    rsi_length: PositiveInt = 25
    rsi_vwap_length: PositiveInt = 25
    rf_period: PositiveInt = 26
    rf_mult: PositiveFloat = 2.3
    cloud_length: PositiveInt = 1
    rmi_length: PositiveInt = 26
    rmi_momentum: PositiveInt = 17
    rmi_oversold: PositiveInt = 33
    rmi_overbought: PositiveInt = 68
    swap_sl_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 1.2
    stop_loss_pct: PositiveFloat = 0.4
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SgbMultiIndicatorCombo(Strategy):
    """Multi-path ADX, range filter, RSI-VWAP, cloud, and RMI combo entries.

    FMZ index 3281 — Dynamic-Multi-indicator-Quantitative-Trading-Strategy.md.
    Executable Pine ORs three long/short paths (VWAP cross+RF, ADX+volume+RSI+cloud,
    RMI+RF). ``strategy.exit`` brackets at ``Position_Price`` ±0.4%/1.2%; swap SL at 2%.
    ADX uses MASANAKAMURA variant; KAMA cloud follows Pine Ehlers ``computeAlpha`` chain.
    Chart ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    2026-08-14: cloud ER/alpha chain matches Pine ``er`` + ``computeAlpha``; RSI on ``low``
    returns 0 when ``up==0`` per Pine ternary.

    2026-09-26: Strategy Refactor V3 managed sizing replaces ``notional_fraction``
    of the account balance; opposite signals close reduce-only first and open only
    once flat; bracket and swap stops latch reduce-only closes (no same-bar
    re-entry) and brackets are rebuilt from the average fill when unrecorded.
    """

    def __init__(self, config: SgbMultiIndicatorComboConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("stop_loss_pct", "swap_sl_pct", "take_profit_pct"):
            if not 0.01 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._volume_sma = SimpleMovingAverage(int(config.volume_length))
        self._rsi_low = _RsiLow(int(config.rsi_length))
        self._rsi_vwap = _RsiSeries(int(config.rsi_vwap_length))
        self._rmi = _RmiMomentum(int(config.rmi_length), int(config.rmi_momentum))
        self._cloud = _EhlersCloudKama(int(config.cloud_length))
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._prev_src: float | None = None
        self._avrng_ema: float | None = None
        self._ac_ema: float | None = None
        self._filt: float | None = None
        self._prev_filt: float | None = None
        self._upward = 0
        self._downward = 0
        self._adx_smooth_tr = 0.0
        self._adx_smooth_plus = 0.0
        self._adx_smooth_minus = 0.0
        self._adx_dx_hist: deque[float] = deque(maxlen=int(config.adx_length))
        self._di_plus = 0.0
        self._di_minus = 0.0
        self._adx = 0.0
        self._prev_close: float | None = None
        self._last_long_bar = -1
        self._last_short_bar = -1
        self._bar_idx = 0
        self._position_price = 0.0
        self._section_longs = 0
        self._section_shorts = 0
        self._sum_long = 0.0
        self._sum_short = 0.0
        self._last_open_long = 0.0
        self._last_open_short = 0.0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
            self._update(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._bar_idx += 1
        signals = self._update(bar, trade=True)
        pending = self._has_pending()

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exits run before indicator readiness and pending-order checks.
        if self._exit_pending:
            self._latch_exit(side)
            return
        # A side already being closed for a reversal keeps its reduce-only close.
        closing = self._pending_reversal != 0 and self._pending_reversal != side
        exited = side != 0 and not closing and self._bracket_exit(high=high, low=low, side=side)
        if signals is None or pending:
            return

        in_long = self._last_long_bar > self._last_short_bar
        in_short = self._last_short_bar > self._last_long_bar
        swap = float(self.config.swap_sl_pct) / 100.0
        swap_long = (
            side == 1
            and in_long
            and not signals["long_condition"]
            and self._last_open_long > 0.0
            and low <= self._last_open_long * (1.0 - swap)
        )
        swap_short = (
            side == -1
            and in_short
            and not signals["short_condition"]
            and self._last_open_short > 0.0
            and high >= self._last_open_short * (1.0 + swap)
        )
        if not exited and not closing and (swap_long or swap_short):
            self._reset_position_state()
            self._latch_exit(side)
            exited = True

        if signals["long_condition"]:
            self._last_long_bar = self._bar_idx
            self._last_open_long = close
            self._section_longs += 1
            self._section_shorts = 0
            self._sum_long += close
            self._sum_short = 0.0
            self._position_price = self._sum_long / self._section_longs
            if not exited and side != 1:
                self._reverse_to(1, side, close)
        elif signals["short_condition"]:
            self._last_short_bar = self._bar_idx
            self._last_open_short = close
            self._section_shorts += 1
            self._section_longs = 0
            self._sum_short += close
            self._sum_long = 0.0
            self._position_price = self._sum_short / self._section_shorts
            if not exited and side != -1:
                self._reverse_to(-1, side, close)

        self._rmi.finalize_bar()

    def _bracket_exit(self, *, high: float, low: float, side: int) -> bool:
        """Source TP/SL bracket at ``Position_Price``; rebuilt from the fill when unrecorded."""
        recorded = 1 if self._section_longs > 0 else -1 if self._section_shorts > 0 else 0
        if self._position_price <= 0.0 or recorded != side:
            average_entry = self._average_entry()
            if average_entry is None:
                self._reset_position_state()
                self._latch_exit(side)
                return True
            self._reset_position_state()
            self._position_price = average_entry
            if side == 1:
                self._section_longs, self._sum_long = 1, average_entry
            else:
                self._section_shorts, self._sum_short = 1, average_entry
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        price = self._position_price
        if side == 1:
            hit = high >= price * (1.0 + tp) or low <= price * (1.0 - sl)
        else:
            hit = low <= price * (1.0 - tp) or high >= price * (1.0 + sl)
        if hit:
            self._reset_position_state()
            self._latch_exit(side)
        return hit

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _update(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        src = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._volume_sma.update_raw(volume)
        self._rsi_low.update(low)
        self._update_vwap(close, volume)
        self._rmi.update(close)
        rf = self._update_range_filter(src, high, low)
        adx = self._update_adx(high, low, close)
        cloud = self._update_kama(src)
        if rf is None or adx is None or cloud is None:
            self._prev_close = close
            return None
        if self._rsi_low.value is None or not self._volume_sma.initialized:
            self._prev_close = close
            return None

        l_rf, s_rf = rf
        l_adx, s_adx = adx
        l_cloud, s_cloud = cloud
        rsi = self._rsi_low.value
        vol_ok = volume > float(self._volume_sma.value) * float(self.config.volume_mult)
        l_vap = self._rsi_vwap.crossover(13.0)
        s_vap = self._rsi_vwap.crossunder(68.0)
        l_rsi = rsi < 70.0
        s_rsi = rsi > 30.0
        l_rmi = self._rmi.crossover(float(self.config.rmi_oversold))
        s_rmi = self._rmi.crossunder(float(self.config.rmi_overbought))

        l_1 = l_vap and l_rf and not s_adx
        s_1 = s_vap and s_rf and not l_adx
        l_2 = l_adx and vol_ok and l_rsi and l_cloud
        s_2 = s_adx and vol_ok and s_rsi and s_cloud
        l_3 = l_rmi and l_rf and not s_adx
        s_3 = s_rmi and s_rf and not l_adx
        long_condition = l_1 or l_2 or l_3
        short_condition = s_1 or s_2 or s_3
        self._prev_close = close
        if not trade:
            self._rmi.finalize_bar()
        return {"long_condition": long_condition, "short_condition": short_condition}

    def _update_vwap(self, close: float, volume: float) -> None:
        if volume <= 0.0:
            return
        self._cum_pv += close * volume
        self._cum_vol += volume
        vwap = self._cum_pv / self._cum_vol
        self._rsi_vwap.update(vwap)

    def _update_range_filter(
        self,
        src: float,
        high: float,
        low: float,
    ) -> tuple[bool, bool] | None:
        per = int(self.config.rf_period)
        mult = float(self.config.rf_mult)
        if self._prev_src is None:
            self._prev_src = src
            return None
        avrng = ema_next(self._avrng_ema, abs(src - self._prev_src), per)
        self._avrng_ema = avrng
        wper = per * 2 - 1
        self._ac_ema = ema_next(self._ac_ema, avrng, wper)
        smoothrng = (self._ac_ema or avrng) * mult
        prev_filt = self._filt if self._filt is not None else src
        if src > prev_filt:
            filt = max(src - smoothrng, prev_filt)
        else:
            filt = min(src + smoothrng, prev_filt)
        if filt > prev_filt:
            self._upward += 1
        elif filt < prev_filt:
            self._upward = 0
        if filt < prev_filt:
            self._downward += 1
        elif filt > prev_filt:
            self._downward = 0
        self._prev_filt = prev_filt
        self._filt = filt
        self._prev_src = src
        hband = filt + smoothrng
        lband = filt - smoothrng
        return high > hband and self._upward > 0, low < lband and self._downward > 0

    def _update_adx(self, high: float, low: float, close: float) -> tuple[bool, bool] | None:
        length = int(self.config.adx_length)
        if self._prev_close is None:
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        up_move = high - self._prev_close if self._prev_close is not None else 0.0
        down_move = self._prev_close - low if self._prev_close is not None else 0.0
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        if self._adx_smooth_tr == 0.0:
            self._adx_smooth_tr = tr
            self._adx_smooth_plus = plus_dm
            self._adx_smooth_minus = minus_dm
            return None
        self._adx_smooth_tr += tr - self._adx_smooth_tr / length
        self._adx_smooth_plus += plus_dm - self._adx_smooth_plus / length
        self._adx_smooth_minus += minus_dm - self._adx_smooth_minus / length
        if self._adx_smooth_tr == 0.0:
            return None
        self._di_plus = 100.0 * self._adx_smooth_plus / self._adx_smooth_tr
        self._di_minus = 100.0 * self._adx_smooth_minus / self._adx_smooth_tr
        denom = self._di_plus + self._di_minus
        dx = 0.0 if denom == 0.0 else abs(self._di_plus - self._di_minus) / denom * 100.0
        self._adx_dx_hist.append(dx)
        if len(self._adx_dx_hist) < length:
            return None
        self._adx = sum(self._adx_dx_hist) / length
        th = float(self.config.adx_threshold)
        l_adx = self._di_plus > self._di_minus and self._adx > th
        s_adx = self._di_plus < self._di_minus and self._adx > th
        return l_adx, s_adx

    def _update_kama(self, src: float) -> tuple[bool, bool] | None:
        return self._cloud.update(src)

    def _reset_position_state(self) -> None:
        self._position_price = 0.0
        self._section_longs = 0
        self._section_shorts = 0
        self._sum_long = 0.0
        self._sum_short = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _quantity(self, price: float):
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._volume_sma.reset()
        self._rsi_low = _RsiLow(int(self.config.rsi_length))
        self._rsi_vwap = _RsiSeries(int(self.config.rsi_vwap_length))
        self._rmi = _RmiMomentum(int(self.config.rmi_length), int(self.config.rmi_momentum))
        self._cloud = _EhlersCloudKama(int(self.config.cloud_length))
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._prev_src = None
        self._avrng_ema = None
        self._ac_ema = None
        self._filt = None
        self._prev_filt = None
        self._upward = 0
        self._downward = 0
        self._adx_smooth_tr = 0.0
        self._adx_smooth_plus = 0.0
        self._adx_smooth_minus = 0.0
        self._adx_dx_hist.clear()
        self._prev_close = None
        self._last_long_bar = -1
        self._last_short_bar = -1
        self._bar_idx = 0
        self._reset_position_state()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
