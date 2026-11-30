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


def wma_list(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2
    return sum(w * i for i, w in enumerate(window, 1)) / denom


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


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

    def update(self, h: float, l: float, c: float) -> tuple[int, int]:
        prev_dir = self._dir
        atr = self._atr.update(h, l, c)
        if atr is None:
            return prev_dir, self._dir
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
        return prev_dir, self._dir


class _VwapSession:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def step(self, day: str, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = 0.0
            self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


STRATEGY_SLUG = "tv-hull-cross-asuwf"


class HullCrossAsuwfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    keh: PositiveInt = 14
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HullCrossAsuwf(Strategy):
    def __init__(self, config: HullCrossAsuwfConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._src: deque[float] = deque(maxlen=512)
        self._n1: deque[float] = deque(maxlen=16)
        self._n2: deque[float] = deque(maxlen=16)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _hull(self, off: int) -> float | None:
        if len(self._src) < off + int(self.config.keh) + 4:
            return None
        series = list(self._src)
        p = series[: -off] if off else series
        keh = int(self.config.keh)
        h2 = max(1, round(keh / 2))
        sqn = max(1, round(keh**0.5))
        def wma(vals, ln):
            return wma_list(vals[-ln:], ln)
        if len(p) < keh + 1:
            return None
        p1 = p[-keh - 1 : -1] if off else p[:-1]
        p2 = p[-keh - 2 : -2] if off else p[:-2]
        n2ma = 2 * wma(p1, h2) - wma(p1, keh)
        n2ma1 = 2 * wma(p2, h2) - wma(p2, keh)
        if n2ma is None or n2ma1 is None:
            return None
        diff = n2ma - (wma(p1, keh) or 0.0)
        diff1 = n2ma1 - (wma(p2, keh) or 0.0)
        diffs = list(self._src)[-sqn:]
        d1 = wma_list(diffs, sqn)
        d2 = wma_list(list(self._src)[-sqn - 1 : -1], sqn)
        return (d1, d2, diff, diff1)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        src = (o + h + l + c) / 4.0
        self._src.append(src)
        keh = int(self.config.keh)
        if len(self._src) < keh + 8:
            return
        p = list(self._src)
        h2 = max(1, round(keh / 2))
        sqn = max(1, round(keh**0.5))
        p1, p2 = p[-keh - 1 : -1], p[-keh - 2 : -2]
        n2ma = 2 * wma_list(p1, h2) - wma_list(p1, keh)
        nma = wma_list(p1, keh)
        n2ma1 = 2 * wma_list(p2, h2) - wma_list(p2, keh)
        nma1 = wma_list(p2, keh)
        if None in (n2ma, nma, n2ma1, nma1):
            return
        diff, diff1 = n2ma - nma, n2ma1 - nma1
        diffs = [2 * wma_list(p[: -i] if i else p, h2) - wma_list(p[: -i] if i else p, keh) for i in (1, 2)]
        self._n1.append(wma_list([diff], 1))
        # build rolling wma of diff
        diff_hist = []
        for i in range(sqn + keh, 0, -1):
            if len(p) < i + keh + 2:
                continue
            px = p[: -i]
            n2 = 2 * wma_list(px[-keh:], h2) - wma_list(px[-keh:], keh)
            nm = wma_list(px[-keh:], keh)
            if n2 is not None and nm is not None:
                diff_hist.append(n2 - nm)
        if len(diff_hist) < sqn:
            return
        n1 = wma_list(diff_hist[-sqn:], sqn)
        diff2_hist = []
        for i in range(1, sqn + keh):
            px = p[: -i - 1]
            if len(px) < keh + 2:
                continue
            n2 = 2 * wma_list(px[-keh:], h2) - wma_list(px[-keh:], keh)
            nm = wma_list(px[-keh:], keh)
            if n2 is not None and nm is not None:
                diff2_hist.append(n2 - nm)
        if len(diff2_hist) < sqn:
            return
        n2v = wma_list(diff2_hist[-sqn:], sqn)
        if n1 is None or n2v is None or len(self._n1) < 4:
            self._n1.append(n1)
            self._n2.append(n2v)
            return
        n1p = list(self._n1)
        n2p = list(self._n2)
        if len(n1p) < 5 or len(n2p) < 5:
            self._n1.append(n1)
            self._n2.append(n2v)
            return
        longcross1 = (n1 - n1p[-4]) + (n1 - n2p[-5]) * 100
        longcross2 = (n2v - n2p[-4]) + (n2v - n1p[-5]) * 100
        self._n1.append(n1)
        self._n2.append(n2v)
        n1_prev, n2_prev = n1p[-1], n2p[-1]
        iid = self.config.instrument_id
        closelong = n1 < n2v and longcross1 < longcross2
        closeshort = n1 > n2v and longcross1 > longcross2
        if closelong and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if closeshort and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        opentrades = 0
        if self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid):
            opentrades = 1
        if n1 > n2v and longcross1 > longcross2 and opentrades < 1:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        if n1 < n2v and longcross1 < longcross2 and opentrades < 1:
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
