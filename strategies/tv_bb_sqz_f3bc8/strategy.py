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


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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


class _SuperTrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._atr = _Atr(atr_len)
        self._factor = factor
        self._upper: float | None = None
        self._lower: float | None = None
        self._dir = 1
        self.value: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int, int]:
        prev_dir = self._dir
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None, prev_dir, self._dir
        hl2 = (h + l) / 2.0
        up = hl2 + self._factor * atr
        dn = hl2 - self._factor * atr
        if self._upper is None:
            self._upper, self._lower = up, dn
        self._upper = min(up, self._upper) if c < self._upper else up
        self._lower = max(dn, self._lower) if c > self._lower else dn
        if self._dir == -1 and c > self._upper:
            self._dir = 1
        elif self._dir == 1 and c < self._lower:
            self._dir = -1
        self.value = self._lower if self._dir == 1 else self._upper
        return self.value, prev_dir, self._dir


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 1
        self._ready = False

    def update(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        if not self._ready:
            self.psar = l
            self.ep = h
            self.trend = 1
            self._ready = True
            return self.psar, self.trend
        prev_psar = self.psar
        prev_trend = self.trend
        if prev_trend == 1:
            self.psar = min(prev_psar + self.af * (self.ep - prev_psar), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev_psar - self.af * (prev_psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar, self.trend


def vwma_tail(closes: deque[float], vols: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    c = list(closes)[-length:]
    v = list(vols)[-length:]
    den = sum(v)
    if den == 0:
        return None
    return sum(ci * vi for ci, vi in zip(c, v)) / den


def hull_ma(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    half = max(1, length // 2)
    sq = max(1, int(round(length**0.5)))
    w2 = list(closes)[-length:]
    w1 = w2[-half:]
    wma1 = sum(w * j for j, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
    wma2 = sum(w * j for j, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
    raw = 2 * wma1 - wma2
    return raw

import math


class _Rsi:
    def __init__(self, length: int) -> None:
        self.r = _Rma(length)
        self._up = _Rma(length)
        self._dn = _Rma(length)
        self._prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        up = self._up.update(max(ch, 0.0))
        dn = self._dn.update(max(-ch, 0.0))
        if up is None or dn is None:
            return None
        rs = up / dn if dn > 0 else 999999.0
        return 100.0 - 100.0 / (1.0 + rs)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._n = 0

    def update(self, x: float) -> float | None:
        self._n += 1
        if self.v is None:
            if self._n < self.length:
                return None
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


def stoch_of_rsi(rsi_vals: deque[float], length: int) -> float | None:
    if len(rsi_vals) < length:
        return None
    window = list(rsi_vals)[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 50.0
    return 100.0 * (window[-1] - lo) / (hi - lo)


def wma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def percentile_nearest(values: deque[float], rank_pct: float) -> float | None:
    if len(values) < 2:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(rank_pct / 100.0 * (len(ordered) - 1)))))
    return ordered[k]

from datetime import datetime, timezone


def bars_since(cond_hist: deque[bool], current: bool) -> int:
    if current:
        return 0
    n = 0
    for flag in reversed(cond_hist):
        if flag:
            break
        n += 1
    return n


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


class _Tema:
    def __init__(self, length: int) -> None:
        self._e1 = _Ema(length)
        self._e2 = _Ema(length)
        self._e3 = _Ema(length)

    def update(self, x: float) -> float | None:
        e1 = self._e1.update(x)
        if e1 is None:
            return None
        e2 = self._e2.update(e1)
        if e2 is None:
            return None
        e3 = self._e3.update(e2)
        if e3 is None:
            return None
        return 3.0 * (e1 - e2) + e3


def linreg_pair(window: deque[float], length: int) -> tuple[float | None, float | None]:
    if len(window) < length:
        return None, None
    w = list(window)[-length:]
    n = len(w)
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(w) / n
    num = sum((xs[i] - mx) * (w[i] - my) for i in range(n))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return my, my
    slope = num / den
    intercept = my - slope * mx
    y0 = intercept + slope * (n - 1)
    y1 = intercept + slope * (n - 2)
    return y0, y1


class _VwapDay:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, day: str, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = 0.0
            self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.prev = self.value
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 1
        self._ready = False
        self.hist: deque[float] = deque(maxlen=4)
        self.tr_hist: deque[int] = deque(maxlen=4)

    def update(self, h: float, l: float, c: float) -> tuple[float, float, int] | None:
        if not self._ready:
            self.psar = l
            self.ep = h
            self.trend = 1
            self._ready = True
            self.hist.append(self.psar)
            self.tr_hist.append(self.trend)
            return self.psar, self.psar, self.trend
        prev_psar = self.psar
        prev_trend = self.trend
        if prev_trend == 1:
            self.psar = min(prev_psar + self.af * (self.ep - prev_psar), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev_psar - self.af * (prev_psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        p2 = self.hist[-1] if self.hist else self.psar
        self.hist.append(self.psar)
        self.tr_hist.append(self.trend)
        return p2, self.psar, self.trend


class _DmiAdx:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._adx = _Rma(adxlen)
        self._ph = self._pl = self._pc = None
        self.plus = self.minus = 0.0
        self.adx = 0.0

    def update(self, h: float, l: float, c: float) -> tuple[float, float, float] | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        down = self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        tr_r = self._tr.update(tr)
        p_r = self._plus.update(p_dm)
        m_r = self._minus.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (tr_r, p_r, m_r) or tr_r == 0:
            return None
        self.plus = 100.0 * p_r / tr_r
        self.minus = 100.0 * m_r / tr_r
        den = self.plus + self.minus
        dx = 100.0 * abs(self.plus - self.minus) / (1.0 if den == 0 else den)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        return self.adx, self.plus, self.minus


def bcwsma(prev: float | None, src: float, length: int, weight: int = 1) -> float:
    if prev is None:
        return src
    return (weight * src + (length - weight) * prev) / length


class _Mfi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tp: float | None = None
        self._pos: deque[float] = deque(maxlen=length)
        self._neg: deque[float] = deque(maxlen=length)

    def update(self, h: float, l: float, c: float, vol: float) -> float | None:
        tp = (h + l + c) / 3.0
        if self._tp is None:
            self._tp = tp
            return None
        raw = tp * vol
        if tp > self._tp:
            self._pos.append(raw)
            self._neg.append(0.0)
        else:
            self._pos.append(0.0)
            self._neg.append(raw)
        self._tp = tp
        if len(self._pos) < self.length:
            return None
        sp = sum(self._pos)
        sn = sum(self._neg)
        if sn == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + sp / sn)
STRATEGY_SLUG = "tv-bb-sqz-f3bc8"


class BbSqzF3bc8Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 14
    bb_mult: PositiveFloat = 1.0
    threshold: PositiveInt = 50
    sq_len: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    atr_len: PositiveInt = 30
    atr_mult: PositiveFloat = 1.4
    rr_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BbSqzF3bc8(Strategy):
    def __init__(self, config: BbSqzF3bc8Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._src: deque[float] = deque(maxlen=64)
        self._hs: deque[float] = deque(maxlen=64)
        self._ls: deque[float] = deque(maxlen=64)
        self._cs: deque[float] = deque(maxlen=64)
        self._ema_u: deque[float] = deque(maxlen=64)
        self._ema_l: deque[float] = deque(maxlen=64)
        self._bull = self._bear = 0.0
        self._pb = self._pe = None
        self._atr_band = _Rma(3)
        self._atr = _Atr(int(config.atr_len))
        self._long_sl = self._long_tp = self._short_sl = self._short_tp = None
        self._long_ent = self._short_ent = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _squeeze_green(self) -> bool:
        n = int(self.config.sq_len)
        if len(self._cs) < n:
            return False
        cs = list(self._cs)[-n:]
        hs = list(self._hs)[-n:]
        ls = list(self._ls)[-n:]
        basis = sum(cs) / n
        dev = (sum((x - basis) ** 2 for x in cs) / n) ** 0.5 * float(self.config.bb_std)
        bb_u, bb_l = basis + dev, basis - dev
        trs = [hs[i] - ls[i] for i in range(n)]
        kc = sum(trs) / n
        kc_u2, kc_l2 = basis + kc * 2.0, basis - kc * 2.0
        no_sqz = bb_l < kc_l2 or bb_u > kc_u2
        return no_sqz

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c, h, l = bar.close.as_double(), bar.high.as_double(), bar.low.as_double()
        self._src.append(c)
        self._cs.append(c)
        self._hs.append(h)
        self._ls.append(l)
        n = int(self.config.bb_len)
        if len(self._src) < n:
            return
        st = stdev_tail(self._src, n)
        ema = _Ema(n)
        ema_v = None
        for x in list(self._src)[-n:]:
            ema_v = ema.update(x)
        if st is None or ema_v is None:
            return
        upper, lower = ema_v + st * float(self.config.bb_mult), ema_v - st * float(self.config.bb_mult)
        bull_num = bear_num = bull_den = bear_den = 0.0
        srcs = list(self._src)[-n:]
        for i in range(n):
            bull_num += max(srcs[i] - upper, 0.0)
            bear_num += max(lower - srcs[i], 0.0)
            bull_den += abs(srcs[i] - upper)
            bear_den += abs(lower - srcs[i])
        bull = 0.0 if bull_den == 0 else bull_num / bull_den * 100.0
        bear = 0.0 if bear_den == 0 else bear_num / bear_den * 100.0
        bull_cross = self._pb is not None and self._pb <= float(self.config.threshold) < bull
        bear_cross = self._pe is not None and self._pe <= float(self.config.threshold) < bear
        self._pb, self._pe = bull, bear
        atr = self._atr.update(h, l, c)
        if atr is None:
            return
        band_up = self._atr_band.update(c + atr * float(self.config.atr_mult))
        band_dn = self._atr_band.update(c - atr * float(self.config.atr_mult))
        if band_up is None or band_dn is None:
            return
        sq_ok = self._squeeze_green()
        iid = self.config.instrument_id
        if self._long_ent and self._long_sl and self._long_tp:
            half = self._long_ent + (self._long_tp - self._long_ent) * 0.5
            stop = self._long_ent if h >= half else self._long_sl
            if l <= stop or h >= self._long_tp:
                self.close_all_positions(iid, reduce_only=True)
                self._long_ent = self._long_sl = self._long_tp = None
        if self._short_ent and self._short_sl and self._short_tp:
            half = self._short_ent - (self._short_ent - self._short_tp) * 0.5
            stop = self._short_ent if l <= half else self._short_sl
            if h >= stop or l <= self._short_tp:
                self.close_all_positions(iid, reduce_only=True)
                self._short_ent = self._short_sl = self._short_tp = None
        if bull_cross and sq_ok and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._long_ent = c
            self._long_sl = band_dn
            self._long_tp = c + (c - band_dn) * float(self.config.rr_ratio)
        if bear_cross and sq_ok and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._short_ent = c
            self._short_sl = band_up
            self._short_tp = c - (band_up - c) * float(self.config.rr_ratio)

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
