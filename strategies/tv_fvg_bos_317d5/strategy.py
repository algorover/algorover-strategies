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


def sma_tail(buf: list[float], n: int) -> float | None:
    if len(buf) < n:
        return None
    return sum(buf[-n:]) / n


def stdev_tail(buf: list[float], n: int) -> float | None:
    if len(buf) < n:
        return None
    w = buf[-n:]
    m = sum(w) / n
    return math.sqrt(sum((x - m) ** 2 for x in w) / n)


def wma_tail(buf: list[float], n: int) -> float | None:
    if len(buf) < n:
        return None
    w = buf[-n:]
    den = n * (n + 1) / 2.0
    return sum((i + 1) * w[n - 1 - i] for i in range(n)) / den


def tma_tail(buf: list[float], length: int) -> float | None:
    half = max(1, (length + 1) // 2)
    if len(buf) < length + half - 1:
        return None
    inner: list[float] = []
    data = list(buf)
    for i in range(len(data) - length + 1):
        chunk = data[i : i + half]
        inner.append(sum(chunk) / len(chunk))
    if len(inner) < half:
        return None
    return sum(inner[-half:]) / half


def hma_tail(buf: list[float], length: int) -> float | None:
    if length < 1:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    wh = wma_tail(buf, half)
    wf = wma_tail(buf, length)
    if wh is None or wf is None:
        return None
    return wma_tail([2.0 * wh - wf], sqrt_l)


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None
        self.value: float | None = None
        self.prev: float | None = None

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
        self.prev = self.value
        self.value = 100.0 if lo == 0 else 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._f = _Ema(fast)
        self._s = _Ema(slow)
        self._sig = _Ema(sig)
        self.hist: float | None = None
        self.prev_hist: float | None = None

    def update(self, c: float) -> float | None:
        ef = self._f.update(c)
        es = self._s.update(c)
        if ef is None or es is None:
            return None
        line = ef - es
        sg = self._sig.update(line)
        if sg is None:
            return None
        self.prev_hist = self.hist
        self.hist = line - sg
        return self.hist


class _Psar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start, self.inc, self.maximum = start, inc, maximum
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
            elif h > self._ep:
                self._ep = h
                self._af = min(self._af + self.inc, self.maximum)
        else:
            sar = sar + self._af * (self._ep - sar)
            if h > sar:
                self._uptrend = True
                sar = self._ep
                self._ep = h
                self._af = self.start
            elif l < self._ep:
                self._ep = l
                self._af = min(self._af + self.inc, self.maximum)
        self.value = sar
        return sar


class _Atr:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc = None
    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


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
        up, down = h - self._ph, self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(p_dm)
        minus = self._minus.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (trur, plus, minus) or trur == 0:
            return None
        p, m = 100.0 * plus / trur, 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
        return adx


class _Atr:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


def ma_select(series: list[float], vols: list[float], kind: str, length: int) -> float | None:
    if len(series) < length:
        return None
    if kind == "EMA":
        ema: float | None = None
        for x in series[-length:]:
            ema = x if ema is None else ema + (2.0 / (length + 1)) * (x - ema)
        return ema
    if kind == "SMA":
        return sma_tail(series, length)
    if kind == "WMA":
        return wma_tail(series, length)
    if kind == "DEMA":
        e1 = ma_select(series, vols, "EMA", length)
        if e1 is None:
            return None
        emas: list[float] = []
        ema = None
        for x in series:
            ema = x if ema is None else ema + (2.0 / (length + 1)) * (x - ema)
            emas.append(ema)
        e2 = emas[-1] if emas else None
        if e2 is None:
            return None
        return 2 * e1 - e2
    if kind == "VWMA" and len(vols) >= length:
        p, v = series[-length:], vols[-length:]
        den = sum(v)
        return None if den <= 0 else sum(pi * vi for pi, vi in zip(p, v)) / den
    return sma_tail(series, length)
STRATEGY_SLUG = "tv-fvg-bos-317d5"


class FvgBos317d5Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_len: PositiveInt = 10
    fvg_expiry: PositiveInt = 20
    atr_len: PositiveInt = 14
    tp_mult: PositiveFloat = 2.0
    sl_buffer: PositiveFloat = 0.1
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.12
    max_equivalent_leverage: PositiveFloat = 10.0


class FvgBos317d5(Strategy):
    def __init__(self, config: FvgBos317d5Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(config.atr_len)
        self._hs: list[float] = []
        self._ls: list[float] = []
        self._last_sh: float | None = None
        self._last_sl: float | None = None
        self._bos_up_bar = -10**9
        self._bos_dn_bar = -10**9
        self._bf_h = self._bf_l = None
        self._bf_bar = -10**9
        self._sf_h = self._sf_l = None
        self._sf_bar = -10**9
        self._sl = self._tp = None
        self._bar_i = 0

    def _bracket(self, iid: InstrumentId, h: float, l: float) -> None:
        if self._sl is None:
            return
        if self.portfolio.is_net_long(iid):
            if l <= self._sl:
                self.close_all_positions(iid, reduce_only=True)
                self._sl = self._tp = None
            elif self._tp is not None and h >= self._tp:
                self.close_all_positions(iid, reduce_only=True)
                self._sl = self._tp = None
        elif self.portfolio.is_net_short(iid):
            if h >= self._sl:
                self.close_all_positions(iid, reduce_only=True)
                self._sl = self._tp = None
            elif self._tp is not None and l <= self._tp:
                self.close_all_positions(iid, reduce_only=True)
                self._sl = self._tp = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _pivot_high(self, sl: int) -> float | None:
        need = sl * 2 + 1
        if len(self._hs) < need:
            return None
        mid = self._hs[-sl - 1]
        win = self._hs[-need:]
        return mid if mid == max(win) else None

    def _pivot_low(self, sl: int) -> float | None:
        need = sl * 2 + 1
        if len(self._ls) < need:
            return None
        mid = self._ls[-sl - 1]
        win = self._ls[-need:]
        return mid if mid == min(win) else None

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._bar_i += 1
        self._hs.append(h)
        self._ls.append(l)
        sl = int(self.config.swing_len)
        sh = self._pivot_high(sl)
        slo = self._pivot_low(sl)
        if sh is not None:
            self._last_sh = sh
        if slo is not None:
            self._last_sl = slo
        if self._last_sh is not None and c > self._last_sh:
            self._bos_up_bar = self._bar_i
        if self._last_sl is not None and c < self._last_sl:
            self._bos_dn_bar = self._bar_i
        if len(self._hs) >= 3:
            if self._ls[-1] > self._hs[-3]:
                if self._bar_i - self._bos_up_bar <= int(self.config.fvg_expiry):
                    self._bf_h, self._bf_l, self._bf_bar = self._ls[-1], self._hs[-3], self._bar_i
            if self._hs[-1] < self._ls[-3]:
                if self._bar_i - self._bos_dn_bar <= int(self.config.fvg_expiry):
                    self._sf_h, self._sf_l, self._sf_bar = self._ls[-3], self._hs[-1], self._bar_i
        atr = self._atr.update(h, l, c)
        if atr is None:
            return
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._bracket(iid, h, l)
        exp = int(self.config.fvg_expiry)
        long_c = (
            self._bf_l is not None
            and self._bar_i - self._bf_bar <= exp
            and l <= float(self._bf_h)
            and c >= float(self._bf_l)
        )
        short_c = (
            self._sf_h is not None
            and self._bar_i - self._sf_bar <= exp
            and h >= float(self._sf_l)
            and c <= float(self._sf_h)
        )
        if long_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._sl = float(self._bf_l) - atr * float(self.config.sl_buffer)
            self._tp = c + atr * float(self.config.tp_mult)
            self._bf_h = self._bf_l = None
            self._open(c, OrderSide.BUY)
        elif short_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._sl = float(self._sf_h) + atr * float(self.config.sl_buffer)
            self._tp = c - atr * float(self.config.tp_mult)
            self._sf_h = self._sf_l = None
            self._open(c, OrderSide.SELL)
        else:
            self._bracket(iid, h, l)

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
