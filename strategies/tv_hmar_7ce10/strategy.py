from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / len(window)


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.n:
                return None
            self.v = sum(self._seed) / self.n
            return self.v
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


def dema_step(closes: deque[float], period: int) -> float | None:
    if len(closes) < period:
        return None
    ema1: float | None = None
    ema2: float | None = None
    for c in closes:
        ema1 = ema_step(ema1, c, period)
        ema2 = ema_step(ema2, ema1, period)
    if ema1 is None or ema2 is None:
        return None
    return 2 * ema1 - ema2
import math
from collections import deque
from datetime import datetime, timezone


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


class _AtrRma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


def rsi_wilder_series(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    cs = list(closes)
    gain = loss = 0.0
    for i in range(-length, 0):
        ch = cs[i] - cs[i - 1]
        gain += max(ch, 0.0)
        loss += max(-ch, 0.0)
    avg_g, avg_l = gain / length, loss / length
    if avg_l == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_g / avg_l)


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._ef = _Ema(fast)
        self._es = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None
        self.prev_line: float | None = None
        self.prev_signal: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        self.prev_line, self.prev_signal = self.line, self.signal
        ef = self._ef.update(c)
        es = self._es.update(c)
        if ef is None or es is None:
            return None, None
        line = ef - es
        sig = self._sig.update(line)
        self.line = line
        self.signal = sig
        return line, sig


class _Psar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start = start
        self.inc = inc
        self.maximum = maximum
        self.value: float | None = None
        self._uptrend = True
        self._af = start
        self._ep = 0.0
        self._bars = 0

    def update(self, h: float, l: float) -> float | None:
        self._bars += 1
        if self._bars == 1:
            self._uptrend = True
            self._ep = h
            self.value = l
            self._af = self.start
            return self.value
        if self.value is None:
            return None
        sar = self.value
        if self._uptrend:
            sar = sar + self._af * (self._ep - sar)
            if l < sar:
                self._uptrend = False
                sar = self._ep
                self._ep = l
                self._af = self.start
            else:
                if h > self._ep:
                    self._ep = h
                    self._af = min(self._af + self.inc, self.maximum)
        else:
            sar = sar + self._af * (self._ep - sar)
            if h > sar:
                self._uptrend = True
                sar = self._ep
                self._ep = h
                self._af = self.start
            else:
                if l < self._ep:
                    self._ep = l
                    self._af = min(self._af + self.inc, self.maximum)
        self.value = sar
        return sar


class _JmaRsi:
    def __init__(self, length: int, phase: int, power: int) -> None:
        self.length = length
        self.phase = phase
        self.power = power
        self.e0 = 0.0
        self.e1 = 0.0
        self.e2 = 0.0
        self.jma = 0.0
        self.prev_jma: float | None = None
        self._init = False

    def update(self, src: float) -> float | None:
        phase_ratio = (
            0.5
            if self.phase < -100
            else 2.5
            if self.phase > 100
            else self.phase / 100.0 + 1.5
        )
        beta = 0.45 * (self.length - 1) / (0.45 * (self.length - 1) + 2)
        alpha = beta**self.power
        if not self._init:
            self.e0 = src
            self.jma = src
            self._init = True
            self.prev_jma = self.jma
            return None
        e0 = (1 - alpha) * src + alpha * self.e0
        e1 = (src - e0) * (1 - beta) + beta * self.e1
        e2 = (e0 + phase_ratio * e1 - self.jma) * (1 - alpha) ** 2 + (alpha**2) * self.e2
        prev = self.jma
        self.jma = e2 + self.jma
        self.e0, self.e1, self.e2 = e0, e1, e2
        self.prev_jma = prev
        return self.jma


def bars_since_last(flags: deque[bool]) -> int:
    for i, v in enumerate(reversed(flags)):
        if v:
            return i
    return len(flags)


def williams_r(h: float, l: float, c: float, highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return -50.0
    return -100.0 * (hh - c) / (hh - ll)


def mfi_like(
    src: float,
    prev_src: float | None,
    vol: float,
    buf: deque[tuple[float, float]],
    n: int,
) -> float | None:
    if prev_src is None:
        return None
    ch = src - prev_src
    upper = vol * src if ch > 0 else 0.0
    lower = vol * src if ch < 0 else 0.0
    buf.append((upper, lower))
    if len(buf) < n:
        return None
    window = list(buf)[-n:]
    su = sum(x[0] for x in window)
    sl = sum(x[1] for x in window)
    if su + sl == 0:
        return 50.0
    return 100.0 * su / (su + sl)


def stoch_rsi_smooth(rsi_hist: deque[float], stoch_len: int, smooth: int) -> float | None:
    if len(rsi_hist) < stoch_len:
        return None
    window = list(rsi_hist)[-stoch_len:]
    hi, lo = max(window), min(window)
    if hi == lo:
        k = 50.0
    else:
        k = 100.0 * (window[-1] - lo) / (hi - lo)
    return k if smooth <= 1 else k


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    return sum(w) / length


def wma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    m = sum(w) / length
    return (sum((x - m) ** 2 for x in w) / length) ** 0.5


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    n = len(y)
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    num = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return y_mean
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


class _ComboKaseState:
    def __init__(self, length: int, ks: int, dl: int, level: float, kds_len: int, kds_lvl: int) -> None:
        self.length = length
        self.ks = ks
        self.dl = dl
        self.level = level
        self.kds_len = kds_len
        self.kds_lvl = max(1, min(4, kds_lvl))
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self.fast_raw: list[float] = []
        self.fast_vals: list[float] = []
        self.trs: list[float] = []
        self.two_rng: list[float] = []
        self.rdiff: list[float] = []
        self.up_c: list[list[float]] = [[], [], [], []]
        self.lo_c: list[list[float]] = [[], [], [], []]
        self.atr: float | None = None
        self.rev = 0.0

    def _atr_step(self, tr: float) -> float | None:
        if self.atr is None:
            if len(self.trs) < self.kds_len:
                return None
            self.atr = sum(self.trs[-self.kds_len :]) / self.kds_len
            return self.atr
        self.atr = (self.atr * (self.kds_len - 1) + tr) / self.kds_len
        return self.atr

    def update(self, h: float, l: float, c: float) -> int | None:
        pc = self.closes[-1] if self.closes else c
        self.highs.append(h)
        self.lows.append(l)
        self.closes.append(c)
        tr = max(h - l, abs(h - pc), abs(l - pc))
        self.trs.append(tr)
        atr = self._atr_step(tr)
        if len(self.highs) >= 2:
            self.two_rng.append(max(self.highs[-2:]) - min(self.lows[-2:]))
        raw = stoch_k(self.highs, self.lows, self.closes, self.length)
        if raw is None or len(self.closes) < 3:
            return None
        self.fast_raw.append(raw)
        vf = sum(self.fast_raw[-self.ks :]) / self.ks if len(self.fast_raw) >= self.ks else raw
        self.fast_vals.append(vf)
        vs = sum(self.fast_vals[-self.dl :]) / self.dl if len(self.fast_vals) >= self.dl else vf
        cs = self.closes
        if cs[-3] < cs[-2] and cs[-1] > cs[-2] and vf < vs and vf > self.level:
            self.rev = 1.0
        elif cs[-3] > cs[-2] and cs[-1] < cs[-2] and vf > vs and vf < self.level:
            self.rev = -1.0
        if atr is None or len(self.highs) <= self.kds_len:
            return None
        sc = atr * (self.kds_len**0.5)
        if sc == 0:
            return None
        rwh = (h - self.lows[-1 - self.kds_len]) / sc
        rwl = (self.highs[-1 - self.kds_len] - l) / sc
        self.rdiff.append(rwh - rwl)
        if len(self.rdiff) < 3:
            return None
        pk = wma_tail(deque(self.rdiff), 3)
        avtr = sma_tail(deque(self.two_rng), 20)
        sd = stdev_tail(deque(self.two_rng), 20)
        if pk is None or avtr is None or sd is None:
            return None
        idx = self.kds_lvl - 1
        for mul in (0.0, 1.0, 2.0, 3.0):
            self.up_c[idx].append(h - avtr - mul * sd)
            self.lo_c[idx].append(l + avtr + mul * sd)
        if len(self.up_c[idx]) < 20:
            return None
        res = max(self.up_c[idx][-20:]) if pk > 0 else min(self.lo_c[idx][-20:])
        kpos = -1 if c < res else 1
        if self.rev == 1.0 and kpos == 1:
            return 1
        if self.rev == -1.0 and kpos == -1:
            return -1
        return 0


class _SupertrendTv:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _AtrRma(period)
        self._upper = 0.0
        self._lower = 0.0
        self._dir = 1

    def update(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None
        hl2 = (h + l) / 2.0
        basic_upper = hl2 + self.factor * atr
        basic_lower = hl2 - self.factor * atr
        if self._dir == -1:
            self._lower = max(basic_lower, self._lower) if self._lower else basic_lower
            if c < self._lower:
                self._dir = 1
                self._upper = basic_upper
        else:
            self._upper = min(basic_upper, self._upper) if self._upper else basic_upper
            if c > self._upper:
                self._dir = -1
                self._lower = basic_lower
        st = self._lower if self._dir == -1 else self._upper
        return st, self._dir


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._avg_gain = _Rma(length)
        self._avg_loss = _Rma(length)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._avg_gain.update(max(ch, 0.0))
        l = self._avg_loss.update(max(-ch, 0.0))
        if g is None or l is None:
            return None
        if l == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / l)


def dmi_adx(
    highs: list[float], lows: list[float], closes: list[float], dilen: int, adxlen: int
) -> tuple[float, float, float] | None:
    if len(closes) < dilen + adxlen + 2:
        return None
    up = highs[-1] - highs[-2]
    down = lows[-2] - lows[-1]
    plus_dm = up if up > down and up > 0 else 0.0
    minus_dm = down if down > up and down > 0 else 0.0
    tr = max(
        highs[-1] - lows[-1],
        abs(highs[-1] - closes[-2]),
        abs(lows[-1] - closes[-2]),
    )
    # lightweight rolling sums
    n = dilen
    plus = minus = trsum = 0.0
    for i in range(-n, 0):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus += up if up > down and up > 0 else 0.0
        minus += down if down > up and down > 0 else 0.0
        trsum += max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    if trsum == 0:
        return None
    pdi = 100.0 * plus / trsum
    mdi = 100.0 * minus / trsum
    dx = abs(pdi - mdi) / (pdi + mdi) * 100.0 if (pdi + mdi) else 0.0
    return pdi, mdi, dx

import math
from collections import deque


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def _hma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_tail([2.0 * w_half - w_full] * sqrt_l, sqrt_l)


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    n = len(window)
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.length:
                return None
            self.v = sum(self._seed) / self.length
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.length - 1) + x) / self.length
        return self.v


class _AtrRma:
    def __init__(self, length: int) -> None:
        self.n = length
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None

    def update(self, x: float) -> float | None:
        if self.prev is None:
            self.prev = x
            return None
        ch = x - self.prev
        self.prev = x
        gain, loss = max(ch, 0.0), max(-ch, 0.0)
        if self.avg_gain is None:
            self.avg_gain, self.avg_loss = gain, loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss <= 0:
            return 100.0
        rs = self.avg_gain / self.avg_loss
        return 100.0 - 100.0 / (1.0 + rs)


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 0
        self._init = False

    def update(self, h: float, l: float) -> float | None:
        if not self._init:
            self.trend = 1
            self.psar = l
            self.ep = h
            self._init = True
            return self.psar
        prev = self.psar
        if self.trend == 1:
            self.psar = min(prev + self.af * (self.ep - prev), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev + self.af * (self.ep - prev), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast = _Ema(fast)
        self.slow = _Ema(slow)
        self.sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        f = self.fast.update(x)
        s = self.slow.update(x)
        if f is None or s is None:
            return None, None
        self.line = f - s
        self.signal = self.sig.update(self.line)
        return self.line, self.signal


class _Supertrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self.factor = factor
        self._atr = _AtrRma(atr_len)
        self._up: float | None = None
        self._dn: float | None = None
        self.dir = 1

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int]:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None, self.dir
        hl2 = (h + l) / 2.0
        up = hl2 - self.factor * atr
        dn = hl2 + self.factor * atr
        if self._up is not None and self._dn is not None:
            up = max(up, self._up) if c > self._up else up
            dn = min(dn, self._dn) if c < self._dn else dn
        prev_dir = self.dir
        if prev_dir == -1:
            self.dir = 1 if c > dn else -1
        else:
            self.dir = -1 if c < up else 1
        self._up, self._dn = up, dn
        st = dn if self.dir == -1 else up
        return st, self.dir
import math
from collections import deque
from datetime import datetime, timezone


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float | None:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    return sum(w) / length


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def aroon_up(highs: deque[float], length: int) -> float | None:
    n = length + 1
    if len(highs) < n:
        return None
    window = list(highs)[-n:]
    bars_since = n - 1 - max(range(n), key=lambda i: window[i])
    return 100.0 * (bars_since + length) / float(length)


def aroon_down(lows: deque[float], length: int) -> float | None:
    n = length + 1
    if len(lows) < n:
        return None
    window = list(lows)[-n:]
    bars_since = n - 1 - min(range(n), key=lambda i: window[i])
    return 100.0 * (bars_since + length) / float(length)


def gamma_wavg_price(closes: deque[float], length: int, gamma: float) -> float | None:
    if len(closes) < length:
        return None
    seg = list(closes)[-length:]
    wsum = wtot = 0.0
    for i in range(length):
        w = math.pow(gamma, i)
        p = seg[-1 - i]
        wsum += p * w
        wtot += w
    return wsum / wtot if wtot else None


def donchian_mid(highs: deque[float], lows: deque[float], length: int) -> float | None:
    if len(highs) < length or len(lows) < length:
        return None
    hh = max(list(highs)[-length:])
    ll = min(list(lows)[-length:])
    return (hh + ll) / 2.0


class _AtrRma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / lo)


class _AugmentedRsi:
    def __init__(self, length: int, smooth: int) -> None:
        self.length = length
        self._src: deque[float] = deque(maxlen=length + 2)
        self._num = _Rma(length)
        self._den = _Rma(length)
        self._signal = _Ema(smooth)
        self.arsi: float | None = None
        self.signal: float | None = None
        self.prev_arsi: float | None = None
        self.prev_signal: float | None = None

    def update(self, src: float) -> None:
        self.prev_arsi, self.prev_signal = self.arsi, self.signal
        self._src.append(src)
        if len(self._src) < 2:
            return
        upper = max(self._src)
        lower = min(self._src)
        r = upper - lower
        d = src - self._src[-2]
        if upper > self._src[-2]:
            diff = r
        elif lower < self._src[-2]:
            diff = -r
        else:
            diff = d
        num = self._num.update(diff)
        den = self._den.update(abs(diff))
        if num is None or den is None or den == 0:
            return
        self.arsi = num / den * 50.0 + 50.0
        self.signal = self._signal.update(self.arsi)
STRATEGY_SLUG = "tv-hmar-7ce10"


class Hmar7ce10Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 13
    hma_len: PositiveInt = 3
    upper: PositiveFloat = 55.0
    lower: PositiveFloat = 45.0
    ovb: PositiveFloat = 70.0
    ovs: PositiveFloat = 30.0
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class Hmar7ce10(Strategy):
    def __init__(self, config: Hmar7ce10Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._rsi_c = _RsiWilder(int(config.rsi_len))
        self._rsi_h = _RsiWilder(int(config.rsi_len))
        self._rsi_l = _RsiWilder(int(config.rsi_len))
        self._rsi_hl = _RsiWilder(int(config.rsi_len))
        self._closes: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._order_status = "None"

    def _hma_rsi(self, series: deque[float], rs: _RsiWilder) -> float | None:
        vals: list[float] = []
        tmp = _RsiWilder(rs.n)
        for x in series:
            rv = tmp.update(x)
            if rv is not None:
                vals.append(rv)
        return _hma(vals, int(self.config.hma_len))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        hl2 = (h + l) / 2.0
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        rc = self._rsi_c.update(c)
        rh = self._rsi_h.update(h)
        rl = self._rsi_l.update(l)
        rhl = self._rsi_hl.update(hl2)
        if rc is None or rh is None or rl is None or rhl is None:
            return
        cls = list(self._closes)
        his = list(self._highs)
        los = list(self._lows)
        rsi_c = _hma([rc], int(self.config.hma_len))  # simplified rolling
        # rolling hma of rsi via stored rsi stream
        self._rc_hist = getattr(self, "_rc_hist", [])
        self._rh_hist = getattr(self, "_rh_hist", [])
        self._rl_hist = getattr(self, "_rl_hist", [])
        self._rhl_hist = getattr(self, "_rhl_hist", [])
        self._rc_hist.append(rc)
        self._rh_hist.append(rh)
        self._rl_hist.append(rl)
        self._rhl_hist.append(rhl)
        rsi_c = _hma(self._rc_hist, int(self.config.hma_len))
        rsi_h = _hma(self._rh_hist, int(self.config.hma_len))
        rsi_l = _hma(self._rl_hist, int(self.config.hma_len))
        rsi_hl2 = _hma(self._rhl_hist, int(self.config.hma_len))
        if rsi_c is None or rsi_h is None or rsi_l is None or rsi_hl2 is None:
            return
        prev_c = self._rc_hist[-2] if len(self._rc_hist) >= 2 else None
        prev_l = self._rl_hist[-2] if len(self._rl_hist) >= 2 else None
        prev_h = self._rh_hist[-2] if len(self._rh_hist) >= 2 else None
        ovb, ovs = float(self.config.ovb), float(self.config.ovs)
        upper, lower = float(self.config.upper), float(self.config.lower)
        prev_status = self._order_status
        buy = (
            prev_c is not None
            and prev_c >= ovb
            and rsi_c < ovb
            and c < hl2
            and rsi_hl2 > ovb
            and self._order_status == "None"
        )
        close_buy = prev_status == "Long" and (
            (prev_c is not None and prev_c <= ovb and rsi_c > ovb)
            or (prev_l is not None and prev_l >= upper and rsi_l < upper)
        )
        sell = (
            prev_c is not None
            and prev_c <= ovs
            and rsi_c > ovs
            and c > hl2
            and rsi_hl2 < ovs
            and self._order_status == "None"
        )
        close_sell = prev_status == "Short" and (
            (prev_c is not None and prev_c >= ovs and rsi_c < ovs)
            or (prev_h is not None and prev_h <= lower and rsi_h > lower)
        )
        iid = self.config.instrument_id
        if buy:
            self._order_status = "Long"
            self._open(c, OrderSide.BUY)
        if sell:
            self._order_status = "Short"
            self._open(c, OrderSide.SELL)
        if close_buy and self.portfolio.is_net_long(iid):
            self._order_status = "None"
            self.close_all_positions(iid, reduce_only=True)
        if close_sell and self.portfolio.is_net_short(iid):
            self._order_status = "None"
            self.close_all_positions(iid, reduce_only=True)

    def _open(self, price: float, side: OrderSide) -> None:
        if self.instrument is None:
            return
        try:
            snap = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price
            )
            c = self.config
            d = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity,
                current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=float(qty),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
            emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": d.target_notional,
                "current_equity": snap.current_equity,
                "current_gross_exposure": snap.current_gross_exposure,
                "reserved_open_order_exposure": snap.reserved_open_order_exposure,
                "maximum_notional": d.maximum_notional,
                "quantity": float(qty),
                "actual_notional": minimums.actual_notional,
            },
        )
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
