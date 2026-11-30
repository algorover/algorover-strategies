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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def percent_rank(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    current = window[-1]
    count_below = sum(1 for v in window if v < current)
    return (count_below / len(window)) * 100.0


def stoch_hlc(
    closes: deque[float], highs: deque[float], lows: deque[float], length: int
) -> float | None:
    if len(closes) < length:
        return None
    hc = list(highs)[-length:]
    lc = list(lows)[-length:]
    cc = closes[-1]
    hh, ll = max(hc), min(lc)
    if hh == ll:
        return 50.0
    return 100.0 * (cc - ll) / (hh - ll)


def rq_kernel_estimate(values: deque[float], h: int, alpha: float) -> float | None:
    if len(values) < h + 1:
        return None
    newest_first = list(reversed(list(values)[-(h + 1) :]))
    denom = float(h * h) * 2.0 * max(alpha, 1e-9)
    weighted = 0.0
    weights = 0.0
    for index, source in enumerate(newest_first):
        w = pow(1.0 + (index * index) / denom, -alpha)
        weights += w
        weighted += w * source
    if weights <= 0:
        return None
    return weighted / weights


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self.prev: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        prev = self.v
        if self.v is None:
            self.v = x
            return None, None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        self.prev = prev
        return self.v, prev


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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._prev: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.value: float | None = None

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        d = src - self._prev
        self._prev = src
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self._avg_gain is None:
            self._avg_gain, self._avg_loss = gain, loss
            return
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)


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
        p = 100.0 * plus / trur
        m = 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
        return adx


class _Smi:
    def __init__(self, k_len: int, d_len: int, ema_len: int) -> None:
        self._k_len = k_len
        self._d_len = d_len
        self._ema = _Ema(ema_len)
        self._ema_rel = _Ema(d_len)
        self._ema_rel2 = _Ema(d_len)
        self._ema_rng = _Ema(d_len)
        self._ema_rng2 = _Ema(d_len)
        self._highs: deque[float] = deque(maxlen=k_len + 2)
        self._lows: deque[float] = deque(maxlen=k_len + 2)
        self.smi: float | None = None
        self.smi_ema: float | None = None
        self.prev_smi: float | None = None
        self.prev_smi_ema: float | None = None

    def update(self, h: float, l: float, c: float) -> None:
        self._highs.append(h)
        self._lows.append(l)
        if len(self._highs) < self._k_len:
            return
        hh = max(list(self._highs)[-self._k_len :])
        ll = min(list(self._lows)[-self._k_len :])
        rng = hh - ll
        rel = c - (hh + ll) / 2.0
        er1 = self._ema_rel.update(rel)
        er2 = self._ema_rel2.update(er1 if er1 is not None else rel)
        rr1 = self._ema_rng.update(rng)
        rr2 = self._ema_rng2.update(rr1 if rr1 is not None else rng)
        if er2 is None or rr2 is None or rr2 == 0:
            return
        self.prev_smi, self.prev_smi_ema = self.smi, self.smi_ema
        self.smi = 200.0 * (er2 / rr2)
        ema_v, _ = self._ema.update(self.smi)
        if ema_v is not None:
            self.smi_ema = ema_v
STRATEGY_SLUG = "tv-ema-tr-5959a"


class EmaTr5959aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    profit_long_pct: PositiveFloat = 35.0
    stop_long_pct: PositiveFloat = 3.0
    profit_short_pct: PositiveFloat = 27.0
    stop_short_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class EmaTr5959a(Strategy):
    def __init__(self, config: EmaTr5959aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._e12 = _Ema(12)
        self._e25 = _Ema(25)
        self._e30 = _Ema(30)
        self._e55 = _Ema(55)
        self._e100 = _Ema(100)
        self._e200 = _Ema(200)
        self._e6 = _Ema(6)
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._take: float | None = None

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
        c, h, l = bar.close.as_double(), bar.high.as_double(), bar.low.as_double()
        e12, p12 = self._e12.update(c)
        e25, p25 = self._e25.update(c)
        e30, p30 = self._e30.update(c)
        e55, p55 = self._e55.update(c)
        e100, p100 = self._e100.update(c)
        e200, p200 = self._e200.update(c)
        e6, p6 = self._e6.update(c)
        if None in (e12, e25, e30, e55, e100, e200, e6):
            return
        if None in (p12, p25, p30, p55, p100, p200, p6):
            return
        if self.portfolio.is_net_long(iid) and self._stop_price and self._take:
            if l <= self._stop_price or h >= self._take:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take = None
        elif self.portfolio.is_net_short(iid) and self._stop_price and self._take:
            if h >= self._stop_price or l <= self._take:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take = None
        go_short = crossed_under(p100, p200, e100, e200)
        go_long = crossed_over(p55, p100, e55, e100) and e12 > e200
        cancel_short = crossed_under(p25, p6, e25, e6)
        cancel_long = crossed_under(p12, p30, e12, e30)
        if go_short and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._stop_price = self._take = None
        if go_long and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._stop_price = self._take = None
        if cancel_short and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._stop_price = self._take = None
        if cancel_long and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._stop_price = self._take = None
        if go_short and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._stop_price = c * (1.0 + float(self.config.stop_short_pct) / 100.0)
            self._take = c * (1.0 - float(self.config.profit_short_pct) / 100.0)
        elif go_long and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._stop_price = c * (1.0 - float(self.config.stop_long_pct) / 100.0)
            self._take = c * (1.0 + float(self.config.profit_long_pct) / 100.0)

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
