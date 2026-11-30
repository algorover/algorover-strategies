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


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        a = 2.0 / (self.length + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = max(1, length)
        self._buf: deque[float] = deque(maxlen=self.length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        w = sum((i + 1) * v for i, v in enumerate(self._buf))
        return w / (self.length * (self.length + 1) / 2)


class _PresentSt:
    """Pine presentTrading supertrend (src-based bands)."""

    def __init__(self, atr_len: int, mult: float) -> None:
        self._atr = _Atr(atr_len)
        self._mult = mult
        self._up = self._dn = None
        self._psrc: float | None = None
        self.trend = 1
        self.prev_trend = 1

    def update(self, src: float, h: float, l: float, c: float) -> None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            self._psrc = src
            return
        hl2 = (h + l) / 2.0
        up = hl2 - self._mult * atr
        dn = hl2 + self._mult * atr
        pup = self._up if self._up is not None else up
        pdn = self._dn if self._dn is not None else dn
        psrc = self._psrc if self._psrc is not None else src
        if src > pup and psrc > pup:
            up = max(up, pup)
        if src < pdn and psrc < pdn:
            dn = min(dn, pdn)
        self.prev_trend = self.trend
        if src > pdn:
            self.trend = 1
        elif src < pup:
            self.trend = -1
        self._up, self._dn, self._psrc = up, dn, src


def linreg_tail(values: deque[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    y = list(values)[-length:]
    n = len(y)
    x0 = n - 1 + offset
    xs = list(range(n))
    x_mean = sum(xs) / n
    y_mean = sum(y) / n
    num = sum((xs[i] - x_mean) * (y[i] - y_mean) for i in range(n))
    den = sum((x - x_mean) ** 2 for x in xs) or 1.0
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * x0


def hma_tail(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_n = max(1, int(round(math.sqrt(length))))
    if len(values) < length + sqrt_n:
        return None
    closes = list(values)
    def wma_on(arr: list[float], ln: int) -> float:
        w = sum((i + 1) * v for i, v in enumerate(arr[-ln:]))
        return w / (ln * (ln + 1) / 2)

    w_half = wma_on(closes, half)
    w_full = wma_on(closes, length)
    raw = 2 * w_half - w_full
    tmp: list[float] = []
    for i in range(len(closes) - sqrt_n + 1, len(closes)):
        segment = closes[: i + 1]
        wh = wma_on(segment, half)
        wf = wma_on(segment, length)
        tmp.append(2 * wh - wf)
    return wma_on(tmp, sqrt_n) if len(tmp) >= sqrt_n else None


class _SslChannel:
    def __init__(self, length: int) -> None:
        self.length = length
        self._highs: deque[float] = deque(maxlen=length + 4)
        self._lows: deque[float] = deque(maxlen=length + 4)
        self._closes: deque[float] = deque(maxlen=8)
        self.hlv = 0.0
        self.ssl_up = 0.0
        self.ssl_down = 0.0
        self.prev_up = 0.0
        self.prev_down = 0.0

    def update(self, h: float, l: float, c: float) -> None:
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        sh = sma_tail(self._highs, self.length)
        sl = sma_tail(self._lows, self.length)
        if sh is None or sl is None:
            return
        self.prev_up, self.prev_down = self.ssl_up, self.ssl_down
        if c > sh:
            self.hlv = 1.0
        elif c < sl:
            self.hlv = -1.0
        self.ssl_down = sh if self.hlv < 0 else sl
        self.ssl_up = sl if self.hlv < 0 else sh


class _TdfiVol:
    def __init__(self, lookback: int) -> None:
        self.lookback = lookback
        self._price = _Ema(lookback)
        self._mma = _Ema(lookback)
        self._smma = _Ema(lookback)
        self._pmma: float | None = None
        self._psmma: float | None = None
        self._abs_buf: deque[float] = deque(maxlen=lookback * 3)

    def update(self, price: float) -> tuple[bool, bool, bool]:
        mma = self._price.update(price * 1000.0)
        if mma is None:
            return False, False, True
        smma = self._mma.update(mma)
        if smma is None:
            return False, False, True
        impet_mma = 0.0 if self._pmma is None else mma - self._pmma
        impet_smma = 0.0 if self._psmma is None else smma - self._psmma
        self._pmma, self._psmma = mma, smma
        divma = abs(mma - smma)
        aver = (impet_mma + impet_smma) / 2.0
        tdf = divma * (aver**2)
        self._abs_buf.append(abs(tdf))
        hi = max(self._abs_buf) if self._abs_buf else abs(tdf) or 1.0
        ntdf = tdf / hi if hi else 0.0
        v_long = ntdf > 0.05
        v_short = ntdf < -0.05
        low_vol = not (v_long or v_short)
        return v_long, v_short, low_vol


class _ConfirmBarState:
    def __init__(self, cb_value: int) -> None:
        self.cb_value = cb_value
        self._highs: deque[float] = deque(maxlen=cb_value + 8)
        self._lows: deque[float] = deque(maxlen=cb_value + 8)
        self._closes: deque[float] = deque(maxlen=8)
        self.hlv = 0
        self.bullish = False

    def update(self, h: float, l: float, c: float) -> bool:
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        n = self.cb_value
        smh = sma_tail(self._highs, n)
        sml = sma_tail(self._lows, n)
        if smh is None or sml is None:
            return self.bullish
        if c > smh:
            self.hlv = 1
        elif c < sml:
            self.hlv = -1
        ssl_down = smh if self.hlv < 0 else sml
        ssl_up = sml if self.hlv < 0 else smh
        self.bullish = ssl_up > ssl_down
        return self.bullish

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def tv_v2_to_iso(tv_dow: int) -> int:
    """Pine v2 dayofweek (Sun=1..Sat=7) -> Python isoweekday (Mon=1..Sun=7)."""
    return 7 if tv_dow == 1 else tv_dow - 1


def resolve_tv_v2_open_day(openday: int) -> int:
    mapping = {3: 2, 4: 3, 5: 4, 1: 5, 7: 6, 6: 7, 2: 1, 8: 0}
    return mapping.get(openday, 5)


def resolve_tv_v2_close_day(closeday: int, open_tv: int) -> int:
    mapping = {3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 1: 7, 2: 1, 8: 0}
    if closeday == 8:
        return 0
    return mapping.get(closeday, 1)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        a = 2.0 / (self.length + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Rsi:
    def __init__(self, length: int) -> None:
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
        if dn == 0:
            return 100.0
        rs = up / dn
        return 100.0 - 100.0 / (1.0 + rs)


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


class _Adx:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._adx = _Rma(adxlen)
        self._ph = self._pl = self._pc = None
        self.adx = 0.0

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        down = self._pl - l
        plus_dm = up if up > down and up > 0 else 0.0
        minus_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(plus_dm)
        minus = self._minus.update(minus_dm)
        self._ph, self._pl, self._pc = h, l, c
        if trur is None or plus is None or minus is None or trur == 0:
            return None
        p = 100.0 * plus / trur
        m = 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        return self.adx


def bb_levels(closes: deque[float], length: int, mult: float) -> tuple[float, float, float] | None:
    if len(closes) < length:
        return None
    window = list(closes)[-length:]
    mid = sum(window) / length
    std = stdev_tail(closes, length)
    if std is None:
        return None
    return mid, mid + mult * std, mid - mult * std


def price_stoch(h: float, l: float, c: float, buf: deque[float], length: int) -> float | None:
    buf.append(c)
    if len(buf) < length:
        return None
    window = list(buf)[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 50.0
    return 100.0 * (c - lo) / (hi - lo)


def cci_value(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = list(closes)[-length:]
    tp = window[-1]
    mean = sum(window) / length
    md = sum(abs(x - mean) for x in window) / length
    if md == 0:
        return 0.0
    return (tp - mean) / (0.015 * md)
STRATEGY_SLUG = "tv-pa-pat-1e8z"


class PaPat1e8zConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sr_len: PositiveInt = 16
    sensitivity: PositiveFloat = 0.018
    stop_pct: PositiveFloat = 0.16
    take_pct: PositiveFloat = 0.095
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class PaPat1e8z(Strategy):
    def __init__(self, config: PaPat1e8zConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._lows: deque[float] = deque(maxlen=64)
        self._highs: deque[float] = deque(maxlen=64)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._lows.append(l)
        self._highs.append(h)
        if len(self._lows) < self.config.sr_len:
            return
        support = min(list(self._lows)[-self.config.sr_len :])
        resistance = max(list(self._highs)[-self.config.sr_len :])
        body = abs(c - o)
        rng = h - l
        if rng <= 0:
            return
        hammer = c > o and (o - l) > body * 2 and (h - c) < body * 0.5
        star = o > c and (h - o) > body * 2 and (c - l) < body * 0.5
        doji = body < rng * 0.1
        pin = (h - max(c, o) > body * 2 and min(c, o) - l < body * 0.5) or (min(c, o) - l > body * 2 and h - max(c, o) < body * 0.5)
        long_cond = (hammer or doji or pin) and c <= support * (1 + self.config.sensitivity)
        short_cond = (star or doji or pin) and c >= resistance * (1 - self.config.sensitivity)
        iid = self.config.instrument_id
        if long_cond and not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid):
            self._open(c, OrderSide.BUY)
        elif short_cond and not self.portfolio.is_net_short(iid) and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.SELL)
        positions = self.cache.positions_open(instrument_id=iid, strategy_id=self.id)
        if positions and self.portfolio.is_net_long(iid):
            ep = float(positions[0].avg_px_open)
            if l <= ep * (1 - self.config.stop_pct) or h >= ep * (1 + self.config.take_pct):
                self.close_all_positions(iid, reduce_only=True)
        if positions and self.portfolio.is_net_short(iid):
            ep = float(positions[0].avg_px_open)
            if h >= ep * (1 + self.config.stop_pct) or l <= ep * (1 - self.config.take_pct):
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
