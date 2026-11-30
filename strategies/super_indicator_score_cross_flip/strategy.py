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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)[-length:]
    return sum(seq) / length


def _stdev_pop(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)[-length:]
    mean = sum(seq) / length
    return sqrt(sum((x - mean) ** 2 for x in seq) / length)


def _wma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)[-length:]
    weights = range(1, length + 1)
    return sum(v * w for v, w in zip(seq, weights)) / sum(weights)


def _hma(closes: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(closes) < length:
        return None
    raw: list[float] = []
    seq = list(closes)
    for end in range(length, len(seq) + 1):
        window = deque(seq[end - length : end], maxlen=length)
        wh = _wma(window, half)
        wf = _wma(window, length)
        if wh is None or wf is None:
            return None
        raw.append(2.0 * wh - wf)
    if len(raw) < sqrt_len:
        return None
    tail = deque(raw[-sqrt_len:], maxlen=sqrt_len)
    return sum(tail) / len(tail)


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _ScalarWilderRma:
    """Pine ``rma()`` on a scalar series."""

    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._pending.append(value)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + value) / self._length
        return self.value


class _SmoothedFn:
    """Pine ``fn(src, length)`` recursive smoother."""

    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = (src + self.value * (self._length - 1)) / self._length
        return self.value


STRATEGY_SLUG = "super-indicator-score-cross-flip"


class SuperIndicatorScoreCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SuperIndicatorScoreCrossFlip(Strategy):
    """Multi-indicator score sum with zero-line crossover entries.

    FMZ index 5188 (综合技术指标策略Multi-indicator-Combination-Strategy.md).
    Shadow/VPT SuperTrend plus SMA, AO, momentum, MACD hist, bull/bear, UO, Ichimoku
    baseline, HMA, Weis wave, TD, ROC, CCI, DMI and adaptive RSI score; long on
    ``crossover(total, 0)``, short on ``crossunder``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``testPeriod()`` disabled in Pine → always active.

    Review 2026-08-20: trend10 uses prior-bar SuperTrend bands; cumulative ``smapoint``;
    Weis volume resets on wave change; DMI uses Pine ``dirmov`` change(high/low) + ``rma``.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite entry closes reduce-only first and
    opens only after ``on_position_closed`` proves the account flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending.
    """

    def __init__(self, config: SuperIndicatorScoreCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cum_spreadvol = 0.0
        self._v_history: deque[float] = deque(maxlen=14)
        self._v_residual_history: deque[float] = deque(maxlen=28)
        self._hl_spread_history: deque[float] = deque(maxlen=28)
        self._out_ema: float | None = None
        self._out_alpha = 2.0 / 6.0
        self._st_atr = _WilderRma(7)
        self._up_trend: float | None = None
        self._down_trend: float | None = None
        self._trend10 = 1
        self._smapoint = 0
        self._bar_index = 0
        self._closes: deque[float] = deque(maxlen=220)
        self._opens: deque[float] = deque(maxlen=220)
        self._hl2s: deque[float] = deque(maxlen=40)
        self._highs: deque[float] = deque(maxlen=60)
        self._lows: deque[float] = deque(maxlen=60)
        self._volumes: deque[float] = deque(maxlen=60)
        self._prev_close: float | None = None
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._prev_hist = 0.0
        self._bull_bear_diffs: deque[float] = deque(maxlen=30)
        self._dmi_plus_rma = _ScalarWilderRma(5)
        self._dmi_minus_rma = _ScalarWilderRma(5)
        self._dmi_tr_rma = _ScalarWilderRma(5)
        self._td = 0
        self._ts = 0
        self._prev_td = 0
        self._prev_ts = 0
        self._td_reset_value = 0
        self._ts_reset_value = 0
        self._wave_trend = 0
        self._wave = 0
        self._wave_vol = 0.0
        self._prev_mov = 0
        self._rr_ema = ExponentialMovingAverage(2)
        self._rr_up = _SmoothedFn(14)
        self._rr_down = _SmoothedFn(14)
        self._adaptive_a: float | None = None
        self._prev_adaptive_a: float | None = None
        self._adaptive_src_history: deque[float] = deque(maxlen=20)
        self._adaptive_changes: deque[float] = deque(maxlen=20)
        self._prev_total = 0.0
        self._total = 0.0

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        src = close

        hilow = (high - low) * 100.0
        openclose = (close - open_px) * 100.0
        spreadvol = 0.0 if hilow == 0.0 else openclose * (volume / hilow)
        self._cum_spreadvol += spreadvol
        vp = self._cum_spreadvol
        self._v_history.append(vp)
        smooth = sum(self._v_history) / len(self._v_history)
        residual = vp - smooth
        self._v_residual_history.append(residual)
        self._hl_spread_history.append(high - low)
        price_spread = _stdev_pop(self._hl_spread_history, 28)
        v_spread = _stdev_pop(self._v_residual_history, 28)
        if price_spread is None or v_spread is None or abs(v_spread) < 1e-12:
            self._prev_close = close
            return None
        shadow = (residual / v_spread) * price_spread
        out1 = (high + shadow) if shadow > 0.0 else (low + shadow)
        self._out_ema = (
            out1
            if self._out_ema is None
            else self._out_alpha * out1 + (1.0 - self._out_alpha) * self._out_ema
        )
        vpt = self._out_ema

        atr_val = self._st_atr.update(high, low, close)
        if atr_val is None or vpt is None:
            return None
        up_lev = vpt - 3.0 * atr_val
        dn_lev = vpt + 3.0 * atr_val
        prev_close = self._prev_close
        prev_up_trend = self._up_trend
        prev_down_trend = self._down_trend
        if prev_close is not None:
            if prev_up_trend is not None and prev_close > prev_up_trend:
                up_lev = max(up_lev, prev_up_trend)
            if prev_down_trend is not None and prev_close < prev_down_trend:
                dn_lev = min(dn_lev, prev_down_trend)
        self._up_trend = up_lev
        self._down_trend = dn_lev
        if prev_down_trend is not None and prev_up_trend is not None:
            if close > prev_down_trend:
                self._trend10 = 1
            elif close < prev_up_trend:
                self._trend10 = -1
        stt = 1 if self._trend10 == 1 else -1
        self._bar_index += 1

        hl2 = (high + low) / 2.0
        self._closes.append(close)
        self._opens.append(open_px)
        self._hl2s.append(hl2)
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)

        sma20 = _sma(self._closes, 20)
        if sma20 is None:
            return None
        if src > sma20:
            self._smapoint += 1
        else:
            self._smapoint -= 1
        smapoint = self._smapoint

        ao_fast = _sma(self._hl2s, 5)
        ao_slow = _sma(self._hl2s, 34)
        aopoint = 0
        if ao_fast is not None and ao_slow is not None:
            ao = ao_fast - ao_slow
            aopoint = 1 if ao > 0 else (-1 if ao < 0 else 0)

        mom = src - list(self._closes)[-15] if len(self._closes) >= 15 else 0.0
        mompoint = 1 if mom > 0 else (-1 if mom < 0 else 0)

        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not (self._macd_fast.initialized and self._macd_slow.initialized):
            return None
        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        hist = macd - float(self._macd_signal.value)
        histpoint = 3 if hist > self._prev_hist else -3
        self._prev_hist = hist

        bull = max(high - open_px, high - (self._prev_close or close), high - low)
        bear = max(open_px - low, (self._prev_close or close) - low, high - low)
        self._bull_bear_diffs.append(bull - bear)
        bb_sma = _sma(self._bull_bear_diffs, 30)
        bbpoint = 1 if bb_sma is not None and bb_sma > 0 else -1

        uopoint = 0
        if len(self._closes) >= 28:
            bp_sum7 = tr_sum7 = bp_sum14 = tr_sum14 = bp_sum28 = tr_sum28 = 0.0
            seq = list(self._closes)
            for offset, length, bp_ref, tr_ref in (
                (7, 7, "bp7", "tr7"),
                (14, 14, "bp14", "tr14"),
                (28, 28, "bp28", "tr28"),
            ):
                _ = offset, bp_ref, tr_ref
                highs_w = list(self._highs)[-length:]
                lows_w = list(self._lows)[-length:]
                closes_w = seq[-length:]
                bp_acc = tr_acc = 0.0
                for i in range(length):
                    prev_c = closes_w[i - 1] if i > 0 else closes_w[0]
                    hh = max(highs_w[i], prev_c)
                    ll = min(lows_w[i], prev_c)
                    bp_acc += closes_w[i] - ll
                    tr_acc += hh - ll
                if length == 7:
                    bp_sum7, tr_sum7 = bp_acc, tr_acc
                elif length == 14:
                    bp_sum14, tr_sum14 = bp_acc, tr_acc
                else:
                    bp_sum28, tr_sum28 = bp_acc, tr_acc
            if tr_sum7 > 0 and tr_sum14 > 0 and tr_sum28 > 0:
                uo = 100.0 * (4.0 * bp_sum7 / tr_sum7 + 2.0 * bp_sum14 / tr_sum14 + bp_sum28 / tr_sum28) / 7.0
                uopoint = 1 if uo > 70 else (-1 if uo < 30 else 0)

        base_line = None
        if len(self._highs) >= 26 and len(self._lows) >= 26:
            highs26 = list(self._highs)[-26:]
            lows26 = list(self._lows)[-26:]
            base_line = (min(lows26) + max(highs26)) / 2.0
        if base_line is None:
            return None
        icpoint = 1 if src > base_line else -1

        hull = _hma(self._closes, 21)
        hmapoint = 2 if hull is not None and src > hull else -2

        mov = 1 if close > (self._prev_close or close) else (-1 if close < (self._prev_close or close) else 0)
        if mov != 0 and mov != self._prev_mov:
            self._wave_trend = mov
        self._prev_mov = mov if mov != 0 else self._prev_mov
        rising = len(self._closes) >= 5 and all(
            list(self._closes)[-i] > list(self._closes)[-i - 1] for i in range(1, 5)
        )
        falling = len(self._closes) >= 5 and all(
            list(self._closes)[-i] < list(self._closes)[-i - 1] for i in range(1, 5)
        )
        is_trending = rising or falling
        prev_wave = self._wave
        if self._wave_trend != self._wave and is_trending:
            self._wave = self._wave_trend
        if self._wave == prev_wave:
            self._wave_vol += volume
        else:
            self._wave_vol = volume
        up1 = self._wave_vol if self._wave == 1 else 0.0
        dn1 = 0.0 if self._wave == 1 else self._wave_vol
        weis = 2 if up1 > dn1 else -2

        self._prev_td = self._td
        self._prev_ts = self._ts
        if len(self._closes) >= 5:
            ref = list(self._closes)[-5]
            if close > ref:
                self._td = self._td + 1 if self._td > 0 else 1
                self._ts = 0
            elif close < ref:
                self._ts = self._ts + 1 if self._ts > 0 else 1
                self._td = 0
            else:
                self._td = 0
                self._ts = 0
        if self._td < self._prev_td:
            self._td_reset_value = self._prev_td
        if self._ts < self._prev_ts:
            self._ts_reset_value = self._prev_ts
        td_up = self._td - self._td_reset_value if self._td > 0 else 0
        td_dn = self._ts - self._ts_reset_value if self._ts > 0 else 0
        td_point = 2 if td_up > 0 else (-2 if td_dn > 0 else 0)

        roc = 0.0
        if len(self._closes) >= 21:
            old = list(self._closes)[-21]
            roc = (close - old) / old * 100.0 if old else 0.0
        roc_point = 1 if roc > 0 else -1

        cci_val = 0.0
        if len(self._closes) >= 21:
            seq21 = list(self._closes)[-21:]
            mean = sum(seq21) / 21.0
            mad = sum(abs(x - mean) for x in seq21) / 21.0
            cci_val = (close - mean) / (0.015 * mad) if mad else 0.0
        cci_point = 2 if cci_val > 0 else -2

        prev_high = list(self._highs)[-2] if len(self._highs) >= 2 else high
        prev_low = list(self._lows)[-2] if len(self._lows) >= 2 else low
        up_chg = high - prev_high
        down_chg = prev_low - low
        plus_src = up_chg if up_chg > down_chg and up_chg > 0.0 else 0.0
        minus_src = down_chg if down_chg > up_chg and down_chg > 0.0 else 0.0
        tr = max(
            high - low,
            abs(high - (self._prev_close or close)),
            abs(low - (self._prev_close or close)),
        )
        tr_rma = self._dmi_tr_rma.update(tr)
        plus_rma = self._dmi_plus_rma.update(plus_src)
        minus_rma = self._dmi_minus_rma.update(minus_src)
        dmi = 0.0
        if tr_rma is not None and plus_rma is not None and minus_rma is not None and tr_rma > 0.0:
            dmi = 100.0 * plus_rma / tr_rma - 100.0 * minus_rma / tr_rma
        dmi_point = 2 if dmi >= 0 else -2

        self._rr_ema.update_raw(close)
        if not self._rr_ema.initialized:
            self._prev_close = close
            return None
        r11 = float(self._rr_ema.value)
        r22 = max(close - r11, 0.0) if close > r11 else 0.0
        r3 = max(r11 - close, 0.0) if close < r11 else 0.0
        r4 = self._rr_up.update(r22)
        r5 = self._rr_down.update(r3)
        rr = 100.0 if r5 == 0.0 else 100.0 - (100.0 / (1.0 + (r4 / r5)))
        self._adaptive_src_history.append(rr)
        if len(self._adaptive_src_history) >= 2:
            self._adaptive_changes.append(
                abs(self._adaptive_src_history[-1] - self._adaptive_src_history[-2]),
            )
        rsi_point = 0
        if len(self._adaptive_src_history) >= 20 and len(self._adaptive_changes) >= 20:
            changes = list(self._adaptive_changes)[-20:]
            src10 = rr
            abs_sum = sum(abs(x) for x in list(self._adaptive_src_history)[-20:])
            er = sum(changes) / abs_sum if abs_sum else 0.0
            dev_fast = _stdev_pop(deque([x * 2 for x in list(self._adaptive_src_history)[-7:]], maxlen=7), 7) or 0.0
            dev_slow = _stdev_pop(deque([x * 2 for x in list(self._adaptive_src_history)[-13:]], maxlen=13), 13) or 0.0
            dev = er * dev_fast + (1.0 - er) * dev_slow
            self._prev_adaptive_a = self._adaptive_a
            if self._bar_index < 9:
                self._adaptive_a = src10
            elif self._adaptive_a is None:
                self._adaptive_a = src10
            elif src10 > (self._adaptive_a + dev):
                self._adaptive_a = src10
            elif src10 < (self._adaptive_a - dev):
                self._adaptive_a = src10
            if self._prev_adaptive_a is not None and self._adaptive_a is not None:
                if self._adaptive_a > self._prev_adaptive_a:
                    rsi_point = 3
                elif self._adaptive_a < self._prev_adaptive_a:
                    rsi_point = -3

        self._prev_total = self._total
        self._total = float(
            rsi_point
            + td_point
            + stt
            + roc_point
            + dmi_point
            + cci_point
            + weis
            + smapoint
            + aopoint
            + mompoint
            + histpoint
            + bbpoint
            + icpoint
            + hmapoint
        )
        self._prev_close = close

        long_sig = _crossed_over(self._prev_total, 0.0, self._total, 0.0)
        short_sig = _crossed_under(self._prev_total, 0.0, self._total, 0.0)
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._cum_spreadvol = 0.0
        self._v_history.clear()
        self._v_residual_history.clear()
        self._hl_spread_history.clear()
        self._out_ema = None
        self._up_trend = None
        self._down_trend = None
        self._trend10 = 1
        self._smapoint = 0
        self._bar_index = 0
        self._dmi_plus_rma = _ScalarWilderRma(5)
        self._dmi_minus_rma = _ScalarWilderRma(5)
        self._dmi_tr_rma = _ScalarWilderRma(5)
        self._closes.clear()
        self._opens.clear()
        self._hl2s.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._prev_close = None
        self._prev_hist = 0.0
        self._bull_bear_diffs.clear()
        self._prev_total = 0.0
        self._total = 0.0
        self._exit_pending = False
        self._deferred_entry = None
