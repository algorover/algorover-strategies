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

class _SptTv594:
    def __init__(self, mult: float, atr_len: int) -> None:
        self._mult = mult
        self._atr = _Atr(atr_len)
        self._up: float | None = None
        self._dn: float | None = None
        self.trend = 1
        self._prev_trend = 1
        self._prev_close: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, int, bool, bool]:
        self._prev_trend = self.trend
        buy = sell = False
        atr = self._atr.update(h, l, c)
        if atr is None or self._prev_close is None:
            self._prev_close = c
            return self._prev_trend, self.trend, buy, sell
        src = (h + l) / 2.0
        up = src - self._mult * atr
        dn = src + self._mult * atr
        up1 = self._up if self._up is not None else up
        dn1 = self._dn if self._dn is not None else dn
        if self._prev_close > up1:
            up = max(up, up1)
        if self._prev_close < dn1:
            dn = min(dn, dn1)
        self._up, self._dn = up, dn
        if self.trend == -1 and c > dn1:
            self.trend = 1
        elif self.trend == 1 and c < up1:
            self.trend = -1
        buy = self.trend == 1 and self._prev_trend == -1
        sell = self.trend == -1 and self._prev_trend == 1
        self._prev_close = c
        return self._prev_trend, self.trend, buy, sell


def williams_r(closes: deque[float], highs: deque[float], lows: deque[float], length: int) -> float | None:
    if len(closes) < length or len(highs) < length or len(lows) < length:
        return None
    hc = list(highs)[-length:]
    lc = list(lows)[-length:]
    hi, lo = max(hc), min(lc)
    if hi == lo:
        return -50.0
    return 100.0 * (closes[-1] - hi) / (hi - lo)
STRATEGY_SLUG = "tv-retrace-64511"


class Retrace64511Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 10
    threshold: PositiveInt = 70
    pullback_len: PositiveInt = 10
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Retrace64511(Strategy):
    def __init__(self, config: Retrace64511Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._rsi = _Rsi(int(config.rsi_len))
        self._rsi_buf: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self.trend = 0
        self.last_trend = 0
        self.last_sig = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c, h, l = bar.close.as_double(), bar.high.as_double(), bar.low.as_double()
        self._lows.append(l)
        self._highs.append(h)
        r = self._rsi.update(c)
        if r is None:
            return
        self._rsi_buf.append(r)
        if len(self._rsi_buf) < 2:
            return
        rs = sum(self._rsi_buf) / len(self._rsi_buf)
        pr, cr = self._rsi_buf[-2], rs
        th = float(self.config.threshold)
        if crossed_over(pr, 100.0 - th, cr, 100.0 - th):
            self.trend = 1
            self.last_trend = 1
        elif crossed_under(pr, th, cr, th):
            self.trend = -1
            self.last_trend = -1
        elif cr > th or cr < 100.0 - th:
            self.trend = 0
        n = int(self.config.pullback_len)
        if len(self._lows) <= n or len(self._highs) <= n:
            return
        ll = min(list(self._lows)[-n - 1 : -1])
        hh = max(list(self._highs)[-n - 1 : -1])
        long_pb = self.trend > 0 and l < ll
        short_pb = self.trend < 0 and h > hh
        iid = self.config.instrument_id
        if long_pb and self.last_sig <= 0:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
            self.last_sig = 1
        if short_pb and self.last_sig >= 0:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
            self.last_sig = -1
        if self.portfolio.is_net_long(iid) and c > bar.open.as_double() and rs > th:
            self.close_all_positions(iid, reduce_only=True)
            self.last_sig = 0
        if self.portfolio.is_net_short(iid) and c < bar.open.as_double() and rs < 100.0 - th:
            self.close_all_positions(iid, reduce_only=True)
            self.last_sig = 0
        if self.portfolio.is_net_long(iid) and rs < 100.0 - th:
            self.close_all_positions(iid, reduce_only=True)
            self.last_sig = 0
        if self.portfolio.is_net_short(iid) and rs > th:
            self.close_all_positions(iid, reduce_only=True)
            self.last_sig = 0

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
