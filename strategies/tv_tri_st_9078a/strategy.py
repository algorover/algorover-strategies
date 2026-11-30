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

from collections import deque
from datetime import datetime, timezone
import math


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


class _AtrRma:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None
        self.value: float | None = None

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
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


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


class _Tsi:
    def __init__(self, short_len: int, long_len: int) -> None:
        self._pc: float | None = None
        self._es = _Ema(short_len)
        self._el = _Ema(long_len)
        self._as = _Ema(short_len)
        self._al = _Ema(long_len)
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        d = c - self._pc
        self._pc = c
        es = self._es.update(d)
        el = self._el.update(d)
        a_s = self._as.update(abs(d))
        a_l = self._al.update(abs(d))
        if None in (es, el, a_s, a_l) or a_l == 0:
            return None
        self.value = 100.0 * es / a_l
        return self.value


class _DivPivot:
    # RSI pivot divergence latch for Pine lbL lbR entries.

    def __init__(self, lb_l: int, lb_r: int, range_lo: int, range_hi: int) -> None:
        self.lb_l = lb_l
        self.lb_r = lb_r
        self.range_lo = range_lo
        self.range_hi = range_hi
        self._rsi_hist: deque[float] = deque(maxlen=lb_l + lb_r + 8)
        self._px_hist: deque[float] = deque(maxlen=lb_l + lb_r + 8)
        self._bar = -1
        self._last_pl: tuple[int, float, float] | None = None
        self._prev_pl: tuple[int, float, float] | None = None
        self._last_ph: tuple[int, float, float] | None = None
        self._prev_ph: tuple[int, float, float] | None = None
        self.div_bull = False
        self.div_bear = False

    def update(self, rsi: float, price: float) -> None:
        self._bar += 1
        self.div_bull = False
        self.div_bear = False
        self._rsi_hist.append(rsi)
        self._px_hist.append(price)
        w = self.lb_l + self.lb_r + 1
        if len(self._rsi_hist) < w:
            return
        rs = list(self._rsi_hist)[-w:]
        ps = list(self._px_hist)[-w:]
        mid = self.lb_l
        if all(rs[mid] <= rs[i] for i in range(w) if i != mid) and all(rs[mid] < rs[i] for i in range(mid + 1, w)):
            pivot_bar = self._bar - self.lb_r
            self._prev_pl = self._last_pl
            self._last_pl = (pivot_bar, rs[mid], ps[mid])
            if self._prev_pl and self._last_pl:
                b0, r0, p0 = self._prev_pl
                b1, r1, p1 = self._last_pl
                span = b1 - b0
                if self.range_lo <= span <= self.range_hi:
                    if p1 < p0 and r1 > r0:
                        self.div_bull = True
        if all(rs[mid] >= rs[i] for i in range(w) if i != mid) and all(rs[mid] > rs[i] for i in range(mid + 1, w)):
            pivot_bar = self._bar - self.lb_r
            self._prev_ph = self._last_ph
            self._last_ph = (pivot_bar, rs[mid], ps[mid])
            if self._prev_ph and self._last_ph:
                b0, r0, p0 = self._prev_ph
                b1, r1, p1 = self._last_ph
                span = b1 - b0
                if self.range_lo <= span <= self.range_hi:
                    if p1 > p0 and r1 < r0:
                        self.div_bear = True
STRATEGY_SLUG = "tv-tri-st-9078a"


class TriSt9078aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st1_period: PositiveInt = 10
    st1_mult: PositiveFloat = 1.5
    st2_period: PositiveInt = 14
    st2_mult: PositiveFloat = 2.5
    st3_period: PositiveInt = 20
    st3_mult: PositiveFloat = 3.0
    adx_di_len: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TriSt9078a(Strategy):
    def __init__(self, config: TriSt9078aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._st1 = _SupertrendTv(float(config.st1_mult), int(config.st1_period))
        self._st2 = _SupertrendTv(float(config.st2_mult), int(config.st2_period))
        self._st3 = _SupertrendTv(float(config.st3_mult), int(config.st3_period))
        self._tr_r = _Rma(int(config.adx_di_len))
        self._pdm_r = _Rma(int(config.adx_di_len))
        self._mdm_r = _Rma(int(config.adx_di_len))
        self._adx_r = _Rma(int(config.adx_smooth))
        self._ph: float | None = None
        self._pl: float | None = None
        self._stop_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _adx(self, h: float, l: float) -> tuple[float, float, float] | None:
        if self._ph is None:
            self._ph, self._pl = h, l
            return None
        up, down = h - self._ph, self._pl - l
        pdm = up if up > down and up > 0 else 0.0
        mdm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._ph), abs(l - self._pl))
        self._ph, self._pl = h, l
        trv = self._tr_r.update(tr)
        pv = self._pdm_r.update(pdm)
        mv = self._mdm_r.update(mdm)
        if trv is None or trv == 0 or pv is None or mv is None:
            return None
        pdi, mdi = 100.0 * pv / trv, 100.0 * mv / trv
        dx = abs(pdi - mdi) / max(pdi + mdi, 1e-12) * 100.0
        adx = self._adx_r.update(dx)
        if adx is None:
            return None
        return pdi, mdi, adx

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        s1 = self._st1.update(h, l, c)
        s2 = self._st2.update(h, l, c)
        s3 = self._st3.update(h, l, c)
        adx_tuple = self._adx(h, l)
        if s1 is None or s2 is None or s3 is None or adx_tuple is None:
            return
        pdi, mdi, adx = adx_tuple
        l1, l2, l3 = s1[0], s2[0], s3[0]
        t1 = 1 if c > l1 else -1
        t2 = 1 if c > l2 else -1
        t3 = 1 if c > l3 else -1
        strength = t1 + t2 + t3
        long_c = strength == 3 and adx > float(self.config.adx_threshold) and pdi > mdi
        short_c = strength == -3 and adx > float(self.config.adx_threshold) and mdi > pdi
        long_x = t1 == -1
        short_x = t1 == 1
        if self.portfolio.is_net_long(iid):
            if l <= (self._stop_price or l3) or long_x:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = None
        elif self.portfolio.is_net_short(iid):
            if h >= (self._stop_price or l3) or short_x:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = None
        if long_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._stop_price = l3
        elif short_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._stop_price = l3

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
