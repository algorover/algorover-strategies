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
from datetime import datetime, timedelta, timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def ema_step(prev: float | None, x: float, n: int) -> float | None:
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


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


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._atr: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        tr = max(h - l, abs(h - self._prev), abs(l - self._prev))
        self._prev = c
        if self._atr is None:
            self._atr = tr
            return None
        a = 2.0 / (self.n + 1.0)
        self._atr = a * tr + (1.0 - a) * self._atr
        return self._atr


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._avg_g = self._avg_l = 0.0
        self._warm = 0
        self.v: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if self._warm < self.n:
            self._avg_g += g
            self._avg_l += l
            self._warm += 1
            if self._warm < self.n:
                return None
            self._avg_g /= self.n
            self._avg_l /= self.n
        else:
            self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
            self._avg_l = (self._avg_l * (self.n - 1) + l) / self.n
        if self._avg_l == 0:
            self.v = 100.0
        else:
            rs = self._avg_g / self._avg_l
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


class _Wma:
    def __init__(self, n: int) -> None:
        self.n = max(1, int(n))
        self.buf: deque[float] = deque(maxlen=self.n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.n:
            return None
        window = list(self.buf)
        den = self.n * (self.n + 1) / 2.0
        return sum(w * i for i, w in enumerate(window, 1)) / den


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(w * i for i, w in enumerate(window, 1)) / den


class _SupertrendNautilus:
    def __init__(self, mult: float, period: int) -> None:
        self._core = _Atr(period)
        self.mult = mult
        self.dir = 1
        self._up = self._dn = 0.0
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, int]:
        atr = self._core.update(h, l, c)
        prev = self.dir
        hl2 = (h + l) / 2.0
        if atr is None:
            self._pc = c
            return self.dir, prev
        up = hl2 - self.mult * atr
        dn = hl2 + self.mult * atr
        if self._pc is not None:
            up = max(up, self._up) if self._pc > self._up else up
            dn = min(dn, self._dn) if self._pc < self._dn else dn
        self._up, self._dn = up, dn
        if c > self._dn:
            self.dir = -1
        elif c < self._up:
            self.dir = 1
        self._pc = c
        return self.dir, prev


class _QqeBand:
    def __init__(self, rsi_len: int, sf: int, factor: float) -> None:
        self._rsi = _Rsi(rsi_len)
        self.sf = sf
        self.factor = factor
        self._qqe_ema = _Ema(sf)
        self._abs_ema = _Ema(max(1, sf * 2 - 1))
        self._dar_ema = _Ema(max(1, sf * 2 - 1))
        self._prev_qqe: float | None = None
        self.lb: float | None = None
        self.sb: float | None = None
        self.tr = 1

    def update(self, c: float) -> tuple[float | None, float | None, int, int]:
        rsi = self._rsi.update(c)
        if rsi is None:
            return None, None, self.tr, self.tr
        qqe = self._qqe_ema.update(rsi)
        if qqe is None or self._prev_qqe is None:
            if qqe is not None:
                self._prev_qqe = qqe
            return None, None, self.tr, self.tr
        wp = max(1, self.sf * 2 - 1)
        ab = abs(qqe - self._prev_qqe)
        e1 = self._abs_ema.update(ab)
        if e1 is None:
            self._prev_qqe = qqe
            return None, None, self.tr, self.tr
        dar = self._dar_ema.update(e1)
        if dar is None:
            self._prev_qqe = qqe
            return None, None, self.tr, self.tr
        dar *= self.factor
        prev_lb = self.lb if self.lb is not None else qqe - dar
        prev_sb = self.sb if self.sb is not None else qqe + dar
        self.lb = max(prev_lb, qqe - dar) if qqe > prev_lb else qqe - dar
        self.sb = min(prev_sb, qqe + dar) if qqe < prev_sb else qqe + dar
        prev_tr = self.tr
        if crossed_over(self._prev_qqe, prev_sb, qqe, self.sb):
            self.tr = 1
        elif crossed_under(self._prev_qqe, prev_lb, qqe, self.lb):
            self.tr = -1
        band = self.lb if self.tr == 1 else self.sb
        self._prev_qqe = qqe
        return qqe, band, self.tr, prev_tr


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


class _Psar:
    def __init__(self, af0: float, af_step: float, af_max: float) -> None:
        self.af0, self.af_step, self.af_max = af0, af_step, af_max
        self.value: float | None = None
        self._af = af0
        self._ep: float | None = None
        self._trend = 1
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self.value is None:
            self.value = l
            self._ep = h
            self._pc = c
            return None
        prev = self.value
        if self._trend == 1:
            self.value = min(prev, l)
            if h > (self._ep or h):
                self._ep = h
                self._af = min(self._af + self.af_step, self.af_max)
        else:
            self.value = max(prev, h)
            if l < (self._ep or l):
                self._ep = l
                self._af = min(self._af + self.af_step, self.af_max)
        if self._trend == 1 and l < prev:
            self._trend = -1
            self.value = self._ep or h
            self._ep = l
            self._af = self.af0
        elif self._trend == -1 and h > prev:
            self._trend = 1
            self.value = self._ep or l
            self._ep = h
            self._af = self.af0
        self._pc = c
        return self.value


def stdev_tail(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    window = values[-n:]
    mean = sum(window) / n
    var = sum((x - mean) ** 2 for x in window) / n
    return math.sqrt(var)
STRATEGY_SLUG = "tv-ppo-div-7d346"

class PpoDiv7d346Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 12
    slow_len: PositiveInt = 26
    signal_len: PositiveInt = 9
    pivot_len: PositiveInt = 5
    sl_pct: PositiveFloat = 2.0
    tp_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class PpoDiv7d346(Strategy):
    def __init__(self, config: PpoDiv7d346Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _Ema(int(config.fast_len))
        self._slow = _Ema(int(config.slow_len))
        self._highs: deque[float] = deque(maxlen=80)
        self._lows: deque[float] = deque(maxlen=80)
        self._ppos: deque[float] = deque(maxlen=80)
        self._prev_pl = self._prev_ppo_l = self._last_pl = self._last_ppo_l = None
        self._prev_ph = self._prev_ppo_h = self._last_ph = self._last_ppo_h = None
        self._stop_price = self._tp_price = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _ppo(self, c: float) -> float | None:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None or s == 0:
            return None
        return (f - s) / s * 100.0

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        ppo = self._ppo(c)
        if ppo is None:
            return
        self._highs.append(h)
        self._lows.append(l)
        self._ppos.append(ppo)
        n = int(self.config.pivot_len)
        hs, ls, ps = list(self._highs), list(self._lows), list(self._ppos)
        pivot_low = pivot_high = False
        if len(ls) >= 2 * n + 1:
            mid = ls[-n - 1]
            if mid == min(ls[-2 * n - 1 :]):
                pivot_low = True
                self._prev_pl, self._prev_ppo_l = self._last_pl, self._last_ppo_l
                self._last_pl, self._last_ppo_l = mid, ps[-n - 1]
            midh = hs[-n - 1]
            if midh == max(hs[-2 * n - 1 :]):
                pivot_high = True
                self._prev_ph, self._prev_ppo_h = self._last_ph, self._last_ppo_h
                self._last_ph, self._last_ppo_h = midh, ps[-n - 1]
        bull = (
            self._prev_pl is not None
            and self._last_pl is not None
            and self._prev_ppo_l is not None
            and self._last_ppo_l is not None
            and self._last_pl < self._prev_pl
            and self._last_ppo_l > self._prev_ppo_l
            and pivot_low
        )
        bear = (
            self._prev_ph is not None
            and self._last_ph is not None
            and self._prev_ppo_h is not None
            and self._last_ppo_h is not None
            and self._last_ph > self._prev_ph
            and self._last_ppo_h < self._prev_ppo_h
            and pivot_high
        )
        sl, tp = float(self.config.sl_pct), float(self.config.tp_pct)
        if self.portfolio.is_net_long(iid) and self._stop_price and self._tp_price:
            if l <= self._stop_price or h >= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price and self._tp_price:
            if h >= self._stop_price or l <= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if bull:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._stop_price = c * (1 - sl / 100)
                self._tp_price = c * (1 + tp / 100)
        elif bear:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._stop_price = c * (1 + sl / 100)
                self._tp_price = c * (1 - tp / 100)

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
