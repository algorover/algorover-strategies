from __future__ import annotations

import math
from collections import deque


def _calc_rating_ma(ma: float | None, src: float | None) -> float:
    if ma is None or src is None:
        return 0.0
    if ma == src:
        return 0.0
    return 1.0 if ma < src else -1.0


def _calc_rating(buy: bool, sell: bool) -> float:
    if buy:
        return 1.0
    if sell:
        return -1.0
    return 0.0


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._w: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._w.append(x)
        if len(self._w) < self.length:
            return None
        return sum(self._w) / self.length


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, x: float) -> float | None:
        if self.value is None:
            self._seed.append(x)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * x + (1.0 - alpha) * self.value
        return self.value


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._w: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._w.append(x)
        if len(self._w) < self.length:
            return None
        window = list(self._w)
        denom = self.length * (self.length + 1) / 2.0
        return sum(v * (i + 1) for i, v in enumerate(window)) / denom


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev: float | None = None
        self._avg_g: float | None = None
        self._avg_l: float | None = None
        self._seed = 0
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev is None:
            self._prev = close
            return None
        change = close - self._prev
        self._prev = close
        g, l = max(change, 0.0), max(-change, 0.0)
        if self._avg_g is None:
            self._seed += 1
            if self._seed < self.length:
                return None
            self._avg_g = g
            self._avg_l = l
        else:
            self._avg_g = (self._avg_g * (self.length - 1) + g) / self.length
            self._avg_l = (self._avg_l * (self.length - 1) + l) / self.length
        if self._avg_l == 0.0:
            self.value = 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self._avg_g / self._avg_l)
        return self.value


class _Cci:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tp: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self._prev: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tp = (h + l + c) / 3.0
        self._tp.append(tp)
        if len(self._tp) < self.length:
            return None
        mean = sum(self._tp) / self.length
        dev = sum(abs(x - mean) for x in self._tp) / self.length
        if dev == 0.0:
            self.value = 0.0
        else:
            self.value = (tp - mean) / (0.015 * dev)
        self._prev = self.value
        return self.value


class _Dmi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev_h: float | None = None
        self._prev_l: float | None = None
        self._prev_c: float | None = None
        self._tr = _Wilder(length)
        self._plus = _Wilder(length)
        self._minus = _Wilder(length)
        self.adx = _Wilder(length)
        self.plus: float | None = None
        self.minus: float | None = None
        self.value: float | None = None
        self._dx_seed: list[float] = []

    def update(self, h: float, l: float, c: float) -> tuple[float | None, float | None, float | None]:
        if self._prev_h is None:
            self._prev_h, self._prev_l, self._prev_c = h, l, c
            return None, None, None
        up = h - self._prev_h
        down = self._prev_l - l
        plus_dm = up if up > down and up > 0 else 0.0
        minus_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._prev_c), abs(l - self._prev_c))
        self._prev_h, self._prev_l, self._prev_c = h, l, c
        tr_v = self._tr.update(tr)
        p = self._plus.update(plus_dm)
        m = self._minus.update(minus_dm)
        if tr_v is None or p is None or m is None:
            return None, None, None
        self.plus = 100.0 * p / tr_v if tr_v else 0.0
        self.minus = 100.0 * m / tr_v if tr_v else 0.0
        denom = self.plus + self.minus
        dx = abs(self.plus - self.minus) / denom * 100.0 if denom else 0.0
        adx = self.adx.update(dx)
        self.value = adx
        return self.plus, self.minus, adx


class _Wilder:
    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, x: float) -> float | None:
        if self.value is None:
            self._seed.append(x)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + x) / self.length
        return self.value


class _Macd:
    def __init__(self) -> None:
        self._fast = _Ema(12)
        self._slow = _Ema(26)
        self._signal = _Ema(9)
        self.macd: float | None = None
        self.signal: float | None = None

    def update(self, close: float) -> tuple[float | None, float | None]:
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        if fast is None or slow is None:
            return None, None
        self.macd = fast - slow
        self.signal = self._signal.update(self.macd)
        return self.macd, self.signal


class _Wpr:
    def __init__(self, length: int) -> None:
        self.length = length
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        self._highs.append(h)
        self._lows.append(l)
        if len(self._highs) < self.length:
            return None
        hh = max(self._highs)
        ll = min(self._lows)
        if hh == ll:
            self.value = -50.0
        else:
            self.value = (hh - c) / (hh - ll) * -100.0
        return self.value


class _Mom:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=length + 1)
        self.value: float | None = None
        self._prev: float | None = None

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) <= self.length:
            return None
        self._prev = self.value
        self.value = close - self._closes[0]
        return self.value


class TechnicalRatingsEngine:
    """Pine ``ta_presets_signal()`` on one OHLCV stream."""

    def __init__(self, *, is_long: bool, strength: str) -> None:
        self.is_long = is_long
        self.bound = 0.5 if strength == "Strong" else 0.1
        self._closes: deque[float] = deque(maxlen=260)
        self._highs: deque[float] = deque(maxlen=260)
        self._lows: deque[float] = deque(maxlen=260)
        self._volumes: deque[float] = deque(maxlen=30)
        self._hl2: deque[float] = deque(maxlen=40)
        self._sma = {n: _Sma(n) for n in (10, 20, 30, 50, 100, 200)}
        self._ema = {n: _Ema(n) for n in (10, 13, 20, 30, 50, 100, 200)}
        self._vwma = _Sma(20)  # vwma uses weighted by volume in update
        self._vw_num = 0.0
        self._vw_den = 0.0
        self._vw_window: deque[tuple[float, float]] = deque(maxlen=20)
        self._rsi14 = _Rsi(14)
        self._rsi14_stoch = _Rsi(14)
        self._cci = _Cci(20)
        self._dmi = _Dmi(14)
        self._macd = _Macd()
        self._wpr = _Wpr(14)
        self._mom = _Mom(10)
        self._ao_short = _Sma(5)
        self._ao_long = _Sma(34)
        self._stoch_k: deque[float] = deque(maxlen=20)
        self._prev_close = 0.0
        self._prev_plus: float | None = None
        self._prev_minus: float | None = None
        self._prev_ao: float | None = None
        self._prev_ao2: float | None = None
        self._prev_rsi: float | None = None
        self._prev_cci: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._prev_mom: float | None = None
        self._prev_wr: float | None = None
        self._ic_cl: float | None = None
        self._ic_bl: float | None = None
        self._ic_lead1: float | None = None
        self._ic_lead2: float | None = None
        self._donchian9: deque[tuple[float, float]] = deque(maxlen=9)
        self._donchian26: deque[tuple[float, float]] = deque(maxlen=26)
        self._donchian52: deque[tuple[float, float]] = deque(maxlen=52)
        self._stoch_rsi_k: float | None = None
        self._stoch_rsi_d: float | None = None
        self._prev_stoch_k: float | None = None
        self._prev_stoch_d: float | None = None

    def _hma9(self, close: float) -> float | None:
        half = _Wma(4)
        full = _Wma(9)
        final = _Wma(3)
        # simplified: feed close through series
        h = half.update(close)
        f = full.update(close)
        if h is None or f is None:
            return None
        return final.update(2.0 * h - f)

    def _uo(self, trs: list[float], vals: list[float], s: int, m: int, l: int) -> float | None:
        if len(trs) < l or len(vals) < l:
            return None
        v1 = sum(trs[-s:])
        v2 = sum(trs[-m:])
        v3 = sum(trs[-l:])
        v4 = sum(vals[-s:])
        v5 = sum(vals[-m:])
        v6 = sum(vals[-l:])
        if v1 == 0 or v2 == 0 or v3 == 0:
            return None
        var0, var1 = l / s, l / m
        uo = ((v4 / v1) * var0 + (v5 / v2) * var1 + (v6 / v3)) / (var0 + var1 + 1.0)
        return uo * 100.0

    def update(self, o: float, h: float, l: float, c: float, v: float) -> tuple[bool, float] | None:
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._volumes.append(v)
        hl2 = (h + l) / 2.0
        self._hl2.append(hl2)

        if len(self._closes) < 30:
            return None

        sma_vals = {n: self._sma[n].update(c) for n in self._sma}
        ema_vals = {n: self._ema[n].update(c) for n in self._ema}
        self._vw_window.append((c, v))
        if len(self._vw_window) == 20:
            num = sum(p * vol for p, vol in self._vw_window)
            den = sum(vol for _, vol in self._vw_window)
            vwma = num / den if den else c
        else:
            vwma = None

        self._donchian9.append((h, l))
        self._donchian26.append((h, l))
        self._donchian52.append((h, l))
        if len(self._donchian9) >= 9 and len(self._donchian26) >= 26:
            d9 = (min(x[1] for x in self._donchian9) + max(x[0] for x in self._donchian9)) / 2.0
            d26 = (min(x[1] for x in self._donchian26) + max(x[0] for x in self._donchian26)) / 2.0
            self._ic_cl = d9
            self._ic_bl = d26
            self._ic_lead1 = (d9 + d26) / 2.0
        if len(self._donchian52) >= 52:
            self._ic_lead2 = (min(x[1] for x in self._donchian52) + max(x[0] for x in self._donchian52)) / 2.0

        rsi = self._rsi14.update(c)
        cci = self._cci.update(h, l, c)
        plus, minus, adx = self._dmi.update(h, l, c)
        macd, macd_sig = self._macd.update(c)
        wr = self._wpr.update(h, l, c)
        mom = self._mom.update(c)
        ao_s = self._ao_short.update(hl2)
        ao_l = self._ao_long.update(hl2)
        ao = (ao_s - ao_l) if ao_s is not None and ao_l is not None else None

        # stoch
        if len(self._highs) >= 14:
            hh = max(list(self._highs)[-14:])
            ll = min(list(self._lows)[-14:])
            k_raw = (c - ll) / (hh - ll) * 100.0 if hh != ll else 50.0
            self._stoch_k.append(k_raw)
            k_stoch = sum(list(self._stoch_k)[-3:]) / min(3, len(self._stoch_k))
            d_stoch = k_stoch
        else:
            k_stoch = d_stoch = None

        rating_ma = 0.0
        rating_mac = 0.0
        for n, val in sma_vals.items():
            if val is not None:
                rating_ma += _calc_rating_ma(val, c)
                rating_mac += 1.0
        for n, val in ema_vals.items():
            if val is not None:
                rating_ma += _calc_rating_ma(val, c)
                rating_mac += 1.0
        if vwma is not None:
            rating_ma += _calc_rating_ma(vwma, c)
            rating_mac += 1.0

        if (
            self._ic_lead1 is not None
            and self._ic_lead2 is not None
            and self._ic_bl is not None
            and self._ic_cl is not None
        ):
            buy_ic = (
                self._ic_lead1 > self._ic_lead2
                and c > self._ic_lead1
                and c < self._ic_bl
                and self._prev_close < self._ic_cl
                and c > self._ic_cl
            )
            sell_ic = (
                self._ic_lead2 > self._ic_lead1
                and c < self._ic_lead2
                and c > self._ic_bl
                and self._prev_close > self._ic_cl
                and c < self._ic_cl
            )
            rating_ma += _calc_rating(buy_ic, sell_ic)
            rating_mac += 1.0

        rating_ma = rating_ma / rating_mac if rating_mac > 0 else float("nan")

        rating_other = 0.0
        rating_other_c = 0.0
        if rsi is not None and self._prev_rsi is not None:
            rating_other_c += 1.0
            rating_other += _calc_rating(rsi < 30 and self._prev_rsi < rsi, rsi > 70 and self._prev_rsi > rsi)
        if k_stoch is not None and d_stoch is not None and self._prev_k is not None and self._prev_d is not None:
            rating_other_c += 1.0
            rating_other += _calc_rating(
                k_stoch < 20 and d_stoch < 20 and k_stoch > d_stoch and self._prev_k < self._prev_d,
                k_stoch > 80 and d_stoch > 80 and k_stoch < d_stoch and self._prev_k > self._prev_d,
            )
        if cci is not None and self._prev_cci is not None:
            rating_other_c += 1.0
            rating_other += _calc_rating(cci < -100 and cci > self._prev_cci, cci > 100 and cci < self._prev_cci)
        if (
            adx is not None
            and plus is not None
            and minus is not None
            and self._prev_plus is not None
            and self._prev_minus is not None
        ):
            rating_other_c += 1.0
            rating_other += _calc_rating(
                adx > 20 and self._prev_plus < self._prev_minus and plus > minus,
                adx > 20 and self._prev_plus > self._prev_minus and plus < minus,
            )
        if ao is not None and self._prev_ao is not None:
            rating_other_c += 1.0
            cross_up = self._prev_ao <= 0 and ao > 0
            cross_dn = self._prev_ao >= 0 and ao < 0
            rating_other += _calc_rating(
                cross_up or (ao > 0 and self._prev_ao > 0 and ao > self._prev_ao and (self._prev_ao2 or 0) > self._prev_ao),
                cross_dn or (ao < 0 and self._prev_ao < 0 and ao < self._prev_ao and (self._prev_ao2 or 0) < self._prev_ao),
            )
        if mom is not None and self._prev_mom is not None:
            rating_other_c += 1.0
            rating_other += _calc_rating(mom > self._prev_mom, mom < self._prev_mom)
        if macd is not None and macd_sig is not None:
            rating_other_c += 1.0
            rating_other += _calc_rating(macd > macd_sig, macd < macd_sig)
        if wr is not None and self._prev_wr is not None:
            rating_other_c += 1.0
            rating_other += _calc_rating(wr < -80 and wr > self._prev_wr, wr > -20 and wr < self._prev_wr)

        rating_other = rating_other / rating_other_c if rating_other_c > 0 else float("nan")
        rating_total = 0.0
        rating_total_c = 0.0
        if not math.isnan(rating_ma):
            rating_total += rating_ma
            rating_total_c += 1.0
        if not math.isnan(rating_other):
            rating_total += rating_other
            rating_total_c += 1.0
        rating_total = rating_total / rating_total_c if rating_total_c > 0 else float("nan")
        if math.isnan(rating_total):
            return None

        if self.is_long:
            start = rating_total > self.bound
        else:
            start = rating_total < -self.bound

        self._prev_close = c
        self._prev_rsi = rsi
        self._prev_cci = cci
        self._prev_plus = plus
        self._prev_minus = minus
        self._prev_ao2 = self._prev_ao
        self._prev_ao = ao
        self._prev_k = k_stoch
        self._prev_d = d_stoch
        self._prev_mom = mom
        self._prev_wr = wr
        return start, c

    def reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._volumes.clear()
        self._hl2.clear()
        for sma in self._sma.values():
            sma._w.clear()
        for ema in self._ema.values():
            ema._seed.clear()
            ema.value = None
        self._prev_close = 0.0
        self._prev_rsi = None
        self._prev_cci = None
        self._prev_plus = None
        self._prev_minus = None
        self._prev_ao = None
        self._prev_ao2 = None
        self._prev_k = None
        self._prev_d = None
        self._prev_mom = None
        self._prev_wr = None
