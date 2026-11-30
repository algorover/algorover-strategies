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


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def dev_tail(values: list[float], length: int) -> float | None:
    m = sma_tail(values, length)
    if m is None:
        return None
    w = values[-length:]
    return math.sqrt(sum((x - m) ** 2 for x in w) / length)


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


class _AdxDi:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._adx = _Rma(adxlen)
        self._ph = self._pl = self._pc = None
        self.plus = self.minus = self.adx = 0.0

    def update(self, h: float, l: float, c: float) -> None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return
        up, down = h - self._ph, self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(p_dm)
        minus = self._minus.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (trur, plus, minus) or trur == 0:
            return
        self.plus = 100.0 * plus / trur
        self.minus = 100.0 * minus / trur
        den = self.plus + self.minus
        dx = 100.0 * abs(self.plus - self.minus) / (1.0 if den == 0 else den)
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._pc: float | None = None
        self._rma = _Rma(n)

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


def bull_power_value(o, h, l, c, o1, c1, o2, c2) -> float:
    if c < o:
        if c1 < o1:
            return max(h - c1, c - l)
        return max(h - o, c - l)
    if c > o:
        if c1 > o1:
            return h - l
        return max(o - c1, h - l)
    if h - c > c - l:
        if c1 < o1:
            return max(h - c1, c - l)
        return h - o
    if h - c < c - l:
        if c1 > o1:
            return h - l
        return max(o - c, h - l)
    if c1 > o1:
        return max(h - o, c - l)
    if c1 < o1:
        return max(o - c, h - l)
    return h - l


def in_session(ts_ns: int, start_h: int, start_m: int, end_h: int, end_m: int, tz: str) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo(tz))
    minutes = dt.hour * 60 + dt.minute
    s = start_h * 60 + start_m
    e = end_h * 60 + end_m
    if s <= e:
        return s <= minutes < e
    return minutes >= s or minutes < e
STRATEGY_SLUG = "tv-ob-os-3e71d"


class ObOs3e71dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 10
    buy_band: PositiveFloat = 0.92
    sell_band: PositiveFloat = 0.5
    reverse: bool = False
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ObOs3e71d(Strategy):
    def __init__(self, config: ObOs3e71dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=200)
        self._highs: deque[float] = deque(maxlen=200)
        self._lows: deque[float] = deque(maxlen=200)
        self._pos = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        n = int(self.config.length)
        if len(self._closes) <= n:
            return
        cs, hs, ls = list(self._closes), list(self._highs), list(self._lows)
        x = stoch_k(hs, ls, cs, n) or 50.0
        c_len = cs[-(n + 1)]
        n_res = (x / 100.0) if c > c_len else ((100.0 - x) / 100.0)
        if n_res < float(self.config.sell_band):
            self._pos = -1
        elif n_res > float(self.config.buy_band):
            self._pos = 1
        sig = self._pos
        if bool(self.config.reverse) and sig == 1:
            sig = -1
        elif bool(self.config.reverse) and sig == -1:
            sig = 1
        if sig == 1 and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif sig == -1 and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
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
