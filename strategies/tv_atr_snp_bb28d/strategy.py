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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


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


def percentrank_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    cur = window[-1]
    rank = sum(1 for x in window if x <= cur)
    return 100.0 * rank / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[i] for i in range(length)) / denom


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def roc_tail(values: list[float], length: int) -> float | None:
    if len(values) <= length:
        return None
    prev = values[-1 - length]
    if prev == 0:
        return 0.0
    return 100.0 * (values[-1] - prev) / prev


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


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.length:
            return None
        return sum(self.buf) / len(self.buf)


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


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _SupertrendTv:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _Atr(period)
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


class _Dmi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._atr = _Rma(length)
        self._pdm = _Rma(length)
        self._mdm = _Rma(length)
        self._pc: float | None = None
        self._ph: float | None = None
        self._pl: float | None = None
        self.adx: float | None = None
        self._adx = _Rma(length)

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        dn = self._pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._ph, self._pl, self._pc = h, l, c
        a = self._atr.update(tr)
        pd = self._pdm.update(pdm)
        md = self._mdm.update(mdm)
        if a is None or pd is None or md is None or a == 0:
            return self.adx
        dip = 100.0 * pd / a
        dim = 100.0 * md / a
        den = dip + dim
        dx = 100.0 * abs(dip - dim) / den if den else 0.0
        self.adx = self._adx.update(dx)
        return self.adx


def stoch_rsi_kd(closes: list[float], rsi_len: int, stoch_len: int, k_sm: int, d_sm: int) -> tuple[float | None, float | None]:
    rsi = _Rsi(rsi_len)
    raw: list[float] = []
    for c in closes:
        v = rsi.update(c)
        if v is not None:
            raw.append(v)
    if len(raw) < stoch_len:
        return None, None
    k_raw = stoch_k(raw, raw, raw, stoch_len)
    if k_raw is None:
        return None, None
    ks = sma_tail(raw[-(k_sm + stoch_len) :], k_sm) or k_raw
    # rebuild k series for d
    k_series: list[float] = []
    for i in range(stoch_len, len(raw) + 1):
        seg = raw[i - stoch_len : i]
        hh, ll = max(seg), min(seg)
        k_series.append(50.0 if hh == ll else 100.0 * (seg[-1] - ll) / (hh - ll))
    if len(k_series) < k_sm:
        return ks, None
    k_s = sma_tail(k_series, k_sm) or ks
    d = sma_tail(k_series[-(d_sm + k_sm) :], d_sm)
    return k_s, d
STRATEGY_SLUG = "tv-atr-snp-bb28d"


class AtrSnpBb28dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wma_len: PositiveInt = 50
    ema_fast: PositiveInt = 8
    ema_slow: PositiveInt = 21
    ema_thr: PositiveFloat = 0.03
    adx_len: PositiveInt = 14
    adx_min: PositiveFloat = 16.0
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 2.0
    rr: PositiveFloat = 1.5
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class AtrSnpBb28d(Strategy):
    def __init__(self, config: AtrSnpBb28dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._wma = _Sma(int(config.wma_len))
        self._ef = _Ema(int(config.ema_fast))
        self._es = _Ema(int(config.ema_slow))
        self._rsi = _Rsi(14)
        self._dmi = _Dmi(int(config.adx_len))
        self._atr = _Atr(int(config.atr_len))
        self._pc: float | None = None
        self._diff_prev: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None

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
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        wma = self._wma.update(c)
        ef = self._ef.update(c)
        es = self._es.update(c)
        rsi = self._rsi.update(c)
        adx = self._dmi.update(h, l, c)
        atr = self._atr.update(h, l, c)
        if None in (wma, ef, es, rsi, adx, atr) or self._pc is None:
            self._pc = c
            return
        diff = ef - es
        prev = self._diff_prev
        self._diff_prev = diff
        thr = float(self.config.ema_thr)
        longc = diff > thr and prev is not None and diff > prev and 48 < rsi < 65 and c > self._pc and adx > float(self.config.adx_min) and c > wma
        shortc = diff < -thr and prev is not None and diff < prev and 35 < rsi < 52 and c < self._pc and adx > float(self.config.adx_min) and c < wma
        self._pc = c
        if self.portfolio.is_net_long(iid) and self._stop_price is not None:
            if l <= self._stop_price or (self._take_price is not None and h >= self._take_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._take_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price is not None:
            if h >= self._stop_price or (self._take_price is not None and l <= self._take_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._take_price = None
        if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            return
        if longc:
            dist = atr * float(self.config.atr_mult)
            self._open(c, OrderSide.BUY)
            self._stop_price = c - dist
            self._take_price = c + dist * float(self.config.rr)
        elif shortc:
            dist = atr * float(self.config.atr_mult)
            self._open(c, OrderSide.SELL)
            self._stop_price = c + dist
            self._take_price = c - dist * float(self.config.rr)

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
