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


def wma_list(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def hma_last(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_p = max(1, round(math.sqrt(length)))
    raw: list[float] = []
    for end in range(length, len(values) + 1):
        seg = values[:end]
        wh = wma_list(seg, half)
        wf = wma_list(seg, length)
        if wh is None or wf is None:
            continue
        raw.append(2.0 * wh - wf)
    return wma_list(raw, sqrt_p) if len(raw) >= sqrt_p else None


def hurst_tail(closes: list[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = closes[-length:]
    mean = sum(window) / length
    devs = [x - mean for x in window]
    cum: list[float] = []
    s = 0.0
    for d in devs:
        s += d
        cum.append(s)
    r = max(cum) - min(cum)
    var = sum((x - mean) ** 2 for x in window) / length
    sdev = math.sqrt(var)
    if sdev == 0:
        return None
    return math.log(r / sdev) / math.log(length)


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Sma:
    def __init__(self, n: int) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.buf.maxlen:
            return None
        return sum(self.buf) / len(self.buf)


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


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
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


class _Atr:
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


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._ef = _Ema(fast)
        self._es = _Ema(slow)
        self._esig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None
        self.hist: float | None = None
        self._pl = self._ps = self._ph = None

    def update(self, c: float) -> tuple[float | None, float | None, float | None]:
        self._ef.update(c)
        self._es.update(c)
        if self._ef.v is None or self._es.v is None:
            return None, None, None
        self.line = self._ef.v - self._es.v
        self._esig.update(self.line)
        if self._esig.v is None:
            return self.line, None, None
        self.signal = self._esig.v
        self.hist = self.line - self.signal
        return self.line, self.signal, self.hist


def cmf_bar(h: float, l: float, c: float, v: float, period: int, buf: deque[float], vbuf: deque[float]) -> float | None:
    if h == l:
        mfm = 0.0
    else:
        mfm = (((c - l) - (h - c)) / (h - l)) * v
    buf.append(mfm)
    vbuf.append(v)
    if len(buf) < period:
        return None
    mf = sum(list(buf)[-period:])
    vol = sum(list(vbuf)[-period:])
    if vol == 0:
        return 0.0
    return mf / vol


def cmf_velocity(buf: deque[float], vel_len: int) -> float | None:
    if len(buf) < vel_len + 1:
        return None
    window = list(buf)
    diffs = [window[i] - window[i - 1] for i in range(1, len(window))]
    if len(diffs) < vel_len:
        return None
    return sum(diffs[-vel_len:]) / vel_len


def stoch_k(closes: list[float], highs: list[float], lows: list[float], length: int, k_sm: int, d_sm: int) -> tuple[float | None, float | None]:
    if len(closes) < length:
        return None, None
    c, h, l = closes[-length:], highs[-length:], lows[-length:]
    hh, ll = max(h), min(l)
    raw = 50.0 if hh == ll else 100.0 * (c[-1] - ll) / (hh - ll)
    ks: list[float] = [raw]
    vfs: list[float] = []
    for i in range(length, len(closes)):
        seg_h = highs[i - length : i]
        seg_l = lows[i - length : i]
        hh2, ll2 = max(seg_h), min(seg_l)
        vfs.append(50.0 if hh2 == ll2 else 100.0 * (closes[i - 1] - ll2) / (hh2 - ll2))
    if len(vfs) < k_sm:
        return None, None
    fast = sum(vfs[-k_sm:]) / k_sm
    slow = sum(vfs[-d_sm:]) / d_sm if len(vfs) >= d_sm else None
    return fast, slow


def awesome_osc(hl2s: list[float], slow: int, fast: int) -> float | None:
    if len(hl2s) < slow + fast:
        return None
    s1 = sum(hl2s[-fast:]) / fast
    s2 = sum(hl2s[-slow:]) / slow
    return s1 - s2


def ac_pos(hl2s: list[float], slow: int, fast: int) -> int:
    ao = awesome_osc(hl2s, slow, fast)
    if ao is None:
        return 0
    x1 = sum(hl2s[-fast:]) / fast - sum(hl2s[-slow:]) / slow
    mids: list[float] = []
    for end in range(slow + 1, len(hl2s) + 1):
        seg = hl2s[:end]
        mids.append(sum(seg[-fast:]) / fast - sum(seg[-slow:]) / slow)
    if len(mids) < fast + 1:
        return 0
    smooth = sum(mids[-fast:]) / fast
    n_res = x1 - smooth
    prev_smooth = sum(mids[-fast - 1 : -1]) / fast if len(mids) > fast else smooth
    if n_res > 0:
        return 1
    if n_res < 0:
        return -1
    return 0


def dmi_adx(hs: list[float], ls: list[float], cs: list[float], di_len: int, adx_len: int) -> tuple[float | None, float | None, float | None]:
    if len(cs) < di_len + 2:
        return None, None, None
    trs, plus_dm, minus_dm = [], [], []
    for i in range(1, len(cs)):
        tr = max(hs[i] - ls[i], abs(hs[i] - cs[i - 1]), abs(ls[i] - cs[i - 1]))
        up = hs[i] - hs[i - 1]
        dn = ls[i - 1] - ls[i]
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        trs.append(tr)
        plus_dm.append(pdm)
        minus_dm.append(mdm)
    if len(trs) < di_len:
        return None, None, None
    def rma_series(vals: list[float], n: int) -> float:
        v = sum(vals[:n]) / n
        for x in vals[n:]:
            v = (v * (n - 1) + x) / n
        return v
    tr_r = rma_series(trs, di_len)
    p_r = rma_series(plus_dm, di_len)
    m_r = rma_series(minus_dm, di_len)
    if tr_r == 0:
        return 0.0, 0.0, 0.0
    di_p = 100.0 * p_r / tr_r
    di_m = 100.0 * m_r / tr_r
    dx = 100.0 * abs(di_p - di_m) / max(di_p + di_m, 1e-9)
    adx = dx
    return di_p, di_m, adx
STRATEGY_SLUG = "tv-cmf-vel-y2hvd"


class CmfVelY2hvdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 200
    atr_mult: PositiveFloat = 2.0
    atr_period: PositiveInt = 10
    cmf_period: PositiveInt = 11
    cmf_vel_period: PositiveInt = 7
    pl_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_total_exposure_fraction: PositiveFloat = 0.55
    max_equivalent_leverage: PositiveFloat = 10.0


class CmfVelY2hvd(Strategy):
    def __init__(self, config: CmfVelY2hvdConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema_period))
        self._atr = _Atr(int(config.atr_period))
        self._cmf_buf: deque[float] = deque(maxlen=int(config.cmf_period) + 5)
        self._vol_buf: deque[float] = deque(maxlen=int(config.cmf_period) + 5)
        self._cmf_series: deque[float] = deque(maxlen=int(config.cmf_vel_period) + 20)
        self._prev_vel = None
        self._entry: float | None = None
        self._stop_price = self._take_price = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume.as_double()) if bar.volume is not None else 0.0
        self._ema.update(c)
        atr = self._atr.update(h, l, c)
        cmf_v = cmf_bar(h, l, c, v, int(self.config.cmf_period), self._cmf_buf, self._vol_buf)
        if cmf_v is None or atr is None or self._ema.v is None:
            return
        self._cmf_series.append(cmf_v)
        vel = cmf_velocity(self._cmf_series, int(self.config.cmf_vel_period))
        if vel is None:
            return
        pv = self._prev_vel
        self._prev_vel = vel
        ent = self._entry
        if ent is not None:
            if self.portfolio.is_net_long(iid):
                if l <= (self._stop_price or 0) or h >= (self._take_price or 0):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
            elif self.portfolio.is_net_short(iid):
                if h >= (self._stop_price or 0) or l <= (self._take_price or 0):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
        if pv is None:
            return
        if crossed_over(pv, 0.0, vel, 0.0) and self._ema.v < c:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                off = atr * float(self.config.atr_mult)
                self._stop_price = c - off
                self._take_price = c + off * float(self.config.pl_ratio)
                self._open(c, OrderSide.BUY)
                self._entry = c
        elif crossed_under(pv, 0.0, vel, 0.0) and self._ema.v > c:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                off = atr * float(self.config.atr_mult)
                self._stop_price = c + off
                self._take_price = c - off * float(self.config.pl_ratio)
                self._open(c, OrderSide.SELL)
                self._entry = c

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
            emit_order_sizing_rejection(self, reason=str(exc))
