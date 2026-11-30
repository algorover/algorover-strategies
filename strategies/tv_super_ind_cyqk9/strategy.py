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


def wma_tail(values: deque[float], length: int) -> float | None:
    if length <= 0 or len(values) < length:
        return None
    window = list(values)[-length:]
    weights = range(1, length + 1)
    den = length * (length + 1) / 2.0
    return sum(w * j for w, j in zip(window, weights)) / den


def vwma_tail(closes: deque[float], volumes: deque[float], length: int) -> float | None:
    if len(closes) < length or len(volumes) < length:
        return None
    c = list(closes)[-length:]
    v = list(volumes)[-length:]
    denom = sum(v)
    if denom <= 0:
        return None
    return sum(ci * vi for ci, vi in zip(c, v)) / denom


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    return math.sqrt(sum((x - mean) ** 2 for x in window) / length)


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


def _donchian(hs: deque[float], ls: deque[float], n: int) -> float:
    return (max(list(hs)[-n:]) + min(list(ls)[-n:])) / 2.0


def _double_hull(closes: deque[float], offset: int, keh: int) -> tuple[float | None, float | None]:
    if len(closes) < keh + offset + 2:
        return None, None
    seq = list(closes)
    if offset:
        seq = seq[:-offset] if offset < len(seq) else []
    if len(seq) < keh + 2:
        return None, None
    half = max(1, round(keh / 2))
    n2ma = 2.0 * (wma_tail(deque(seq), half) or 0.0) - (wma_tail(deque(seq), keh) or 0.0)
    sqn = max(1, round(math.sqrt(keh)))
    d = deque(seq[-sqn * 2 :])
    d.append(n2ma)
    n1 = wma_tail(d, sqn)
    return n1, n2ma


class _Psar:
    def __init__(self, start: float = 0.02, inc: float = 0.02, mx: float = 0.2) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 1
        self._ready = False

    def update(self, h: float, l: float) -> float | None:
        if not self._ready:
            self.psar = l
            self.ep = h
            self._ready = True
            return self.psar
        prev_psar, prev_trend = self.psar, self.trend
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
            self.psar = max(prev_psar - self.af * (self.psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar
STRATEGY_SLUG = "tv-super-ind-cyqk9"


class SuperIndCyqk9Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    score_smooth: PositiveInt = 1
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SuperIndCyqk9(Strategy):
    def __init__(self, config: SuperIndCyqk9Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._hs: deque[float] = deque(maxlen=128)
        self._ls: deque[float] = deque(maxlen=128)
        self._tt_hist: deque[float] = deque(maxlen=8)
        self._prev_tt: float | None = None
        self._ema_fast = self._ema_slow = self._macd_sig = None
        self._st_up = self._st_dn = 0.0
        self._st_trend = 1
        self._atr_st = _AtrRma(7)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        o = bar.open.as_double()
        self._closes.append(c)
        self._hs.append(h)
        self._ls.append(l)
        if len(self._closes) < 60:
            return
        sma20 = sma_tail(self._closes, 20)
        if sma20 is None:
            return
        smapoint = 1 if c > sma20 else -1
        hl2 = (h + l) / 2.0
        ao = (sma_tail(deque([hl2], maxlen=64), 5) or 0) - (sma_tail(deque([hl2], maxlen=64), 34) or 0)
        if len(self._closes) >= 34:
            highs = deque([(hi + li) / 2.0 for hi, li in zip(list(self._hs)[-34:], list(self._ls)[-34:])])
            ao = (sma_tail(highs, 5) or 0) - (sma_tail(highs, 34) or 0)
        aopoint = 1 if ao > 0 else -1 if ao < 0 else 0
        mom = c - list(self._closes)[-15] if len(self._closes) >= 15 else 0.0
        mompoint = 1 if mom > 0 else -1 if mom < 0 else 0
        self._ema_fast = ema_step(self._ema_fast, c, 12)
        self._ema_slow = ema_step(self._ema_slow, c, 26)
        if self._ema_fast is None or self._ema_slow is None:
            return
        macd = self._ema_fast - self._ema_slow
        self._macd_sig = ema_step(self._macd_sig, macd, 9)
        hist = macd - (self._macd_sig or macd)
        hist_prev = getattr(self, "_hist_prev", hist)
        histpoint = 3 if hist > hist_prev else -3
        self._hist_prev = hist
        base = _donchian(self._hs, self._ls, 26)
        icpoint = 1 if c > base else -1
        bull = max(h - o, o - l)
        bear = max(o - l, h - o)
        if len(self._closes) >= 30:
            bb = sma_tail(deque([bull - bear] * 30), 30) or 0
            bbpoint = 1 if bb > 0 else -1
        else:
            bbpoint = 0
        atr_v = self._atr_st.update(h, l, c) or (h - l)
        if c > self._st_dn:
            self._st_trend = 1
        elif c < self._st_up:
            self._st_trend = -1
        up_lev = c - 3.0 * atr_v
        dn_lev = c + 3.0 * atr_v
        self._st_up = max(self._st_up, up_lev) if self._st_trend == 1 else up_lev
        self._st_dn = min(self._st_dn, dn_lev) if self._st_trend == -1 else dn_lev
        stt = 1 if self._st_trend == 1 else -1
        total = smapoint + aopoint + mompoint + histpoint + bbpoint + icpoint + stt
        self._tt_hist.append(total)
        tt = sma_tail(self._tt_hist, int(self.config.score_smooth)) or total
        up = self._prev_tt is not None and self._prev_tt <= 0 and tt > 0
        down = self._prev_tt is not None and self._prev_tt >= 0 and tt < 0
        self._prev_tt = tt
        iid = self.config.instrument_id
        if up:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        elif down:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)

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
