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



class _TfRsiStoch:
    def __init__(self, rsi_len: int, period_k: int, smooth_k: int) -> None:
        self._rsi = _Rsi(rsi_len)
        self._highs: deque[float] = deque(maxlen=max(period_k + smooth_k + 4, 64))
        self._lows: deque[float] = deque(maxlen=max(period_k + smooth_k + 4, 64))
        self._closes: deque[float] = deque(maxlen=max(period_k + smooth_k + 4, 64))
        self._raw_k: deque[float] = deque(maxlen=smooth_k + 2)
        self.period_k = period_k
        self.smooth_k = smooth_k
        self.rsi: float | None = None
        self.stoch: float | None = None

    def update(self, h: float, l: float, c: float) -> None:
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        rv = self._rsi.update(c)
        if rv is not None:
            self.rsi = rv
        n = self.period_k
        if len(self._closes) < n:
            return
        hh = max(list(self._highs)[-n:])
        ll = min(list(self._lows)[-n:])
        raw = 50.0 if hh == ll else 100.0 * (c - ll) / (hh - ll)
        self._raw_k.append(raw)
        if len(self._raw_k) >= self.smooth_k:
            self.stoch = sum(list(self._raw_k)[-self.smooth_k :]) / self.smooth_k
STRATEGY_SLUG = "tv-powerx-8b3f8"


class Powerx8b3f8Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_mult: PositiveFloat = 1.5
    target_mult: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Powerx8b3f8(Strategy):
    def __init__(self, config: Powerx8b3f8Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._hs: deque[float] = deque(maxlen=64)
        self._ls: deque[float] = deque(maxlen=64)
        self._rsi = _Rsi(7)
        self._macd = _Macd(12, 26, 9)
        self._raw_k: deque[float] = deque(maxlen=32)
        self._k_s: deque[float] = deque(maxlen=8)
        self._prev_green = False
        self._prev_red = False
        self._entry: float | None = None
        self._tp: float | None = None
        self._stop_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _stoch_k(self, h: float, l: float, c: float) -> float | None:
        if len(self._closes) < 14:
            return None
        hh = max(list(self._hs)[-14:])
        ll = min(list(self._ls)[-14:])
        if hh == ll:
            raw = 50.0
        else:
            raw = 100.0 * (c - ll) / (hh - ll)
        self._raw_k.append(raw)
        if len(self._raw_k) < 3:
            return None
        k = sum(list(self._raw_k)[-3:]) / 3.0
        self._k_s.append(k)
        if len(self._k_s) < 3:
            return None
        return sum(list(self._k_s)[-3:]) / 3.0

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._hs.append(h)
        self._ls.append(l)
        self._closes.append(c)
        rsi = self._rsi.update(c)
        st = self._stoch_k(h, l, c)
        line, sig = self._macd.update(c)
        if rsi is None or st is None or line is None or sig is None:
            return
        hist = line - sig
        green = rsi > 50 and st > 50 and hist > 0
        red = rsi < 50 and st < 50 and hist < 0
        black = not green and not red
        adr_vals_h = sma_tail(self._hs, 7)
        adr_vals_l = sma_tail(self._ls, 7)
        if adr_vals_h is None or adr_vals_l is None:
            return
        adr = adr_vals_h - adr_vals_l
        if self.config.allow_long and green and not self._prev_green:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
                self._entry = h
                self._tp = h + float(self.config.target_mult) * adr
                self._stop_price = h - float(self.config.stop_mult) * adr
        if black or red:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._tp = self._stop_price = None
        if self.config.allow_short and red and not self._prev_red:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
                self._entry = l
                self._tp = l - float(self.config.target_mult) * adr
                self._stop_price = l + float(self.config.stop_mult) * adr
        if black or green:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._tp = self._stop_price = None
        if self.portfolio.is_net_long(iid) and self._tp is not None and self._stop_price is not None:
            if h >= self._tp or l <= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._tp = self._stop_price = None
        if self.portfolio.is_net_short(iid) and self._tp is not None and self._stop_price is not None:
            if l <= self._tp or h >= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._tp = self._stop_price = None
        self._prev_green, self._prev_red = green, red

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
