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


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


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


class _Psar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start = start
        self.inc = inc
        self.maximum = maximum
        self.psar = 0.0
        self.af = 0.0
        self.trend = 0
        self.ep = 0.0
        self._initialized = False
        self._o = 0.0
        self._c = 0.0
        self._h = 0.0
        self._l = 0.0

    def update(self, o: float, h: float, l: float, c: float, atr: float) -> float:
        if not self._initialized:
            self._initialized = True
            self.trend = 1 if c > o else -1
            self.psar = l if self.trend == 1 else h
            self.ep = h if self.trend == 1 else l
            self.af = self.start
            self._o, self._h, self._l, self._c = o, h, l, c
            return self.psar
        prev_psar = self.psar
        prev_trend = self.trend
        sar_long_to_short = prev_trend == 1 and c <= prev_psar
        sar_short_to_long = prev_trend == -1 and c >= prev_psar
        trend_change = sar_long_to_short or sar_short_to_long
        if trend_change:
            self.trend = -1 if sar_long_to_short else 1
            self.af = self.start
            self.ep = l if self.trend == -1 else h
            self.psar = self.ep if trend_change else self.psar
        else:
            if self.trend == 1 and h > self.ep:
                self.ep = h
                self.af = min(self.maximum, self.af + self.inc)
            elif self.trend == -1 and l < self.ep:
                self.ep = l
                self.af = min(self.maximum, self.af + self.inc)
        if trend_change:
            self.psar = self.ep
        elif self.trend == 1:
            self.psar = prev_psar + self.af * atr
        else:
            self.psar = prev_psar - self.af * atr
        self._o, self._h, self._l, self._c = o, h, l, c
        return self.psar
STRATEGY_SLUG = "tv-dragon-28f6f"


class Dragon28f6fConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    epvt_len: PositiveInt = 200
    don_len: PositiveInt = 200
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class Dragon28f6f(Strategy):
    def __init__(self, config: Dragon28f6fConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._vols: deque[float] = deque(maxlen=512)
        self._vt = 0.0
        self._psar = _Psar(0.02, 0.02, 0.8)
        self._atr = _Atr(14)
        self._vty: float | None = None
        self._ssarx: float | None = None
        self._pc: float | None = None
        self._psar_prev: float | None = None
        self._vtx_prev: float | None = None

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
        o, h, l, c, v = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), float(bar.volume)
        self._closes.append(c)
        self._vols.append(v)
        atr = self._atr.update(h, l, c) or (h - l)
        if len(self._closes) < 3:
            return
        cs = list(self._closes)
        prev = cs[-2]
        if prev != 0:
            self._vt += (c - prev) / prev * v
        n = int(self.config.epvt_len)
        vtx = self._vt
        if len(cs) >= n:
            seg = [self._vt]
            hh = max(cs[-n:])
            ll = min(cs[-n:])
            basex = (hh + ll) / 2.0
            vtx = self._vt - basex
        psar = self._psar.update(o, h, l, c, atr)
        if self._pc is None or self._psar_prev is None or self._vtx_prev is None:
            self._pc = c
            self._psar_prev = psar
            self._vtx_prev = vtx
            return
        if crossed_over(self._vtx_prev, 0.0, vtx, 0.0):
            self._vty = c
        if crossed_over(self._psar_prev, self._pc, psar, c) or crossed_under(self._psar_prev, self._pc, psar, c):
            self._ssarx = c
        max_drag = max(self._ssarx or c, self._vty or c)
        min_drag = min(self._ssarx or c, self._vty or c)
        dragon_buy = crossed_over(self._pc, max_drag, c, max_drag) or crossed_over(self._pc, min_drag, c, min_drag)
        dragon_buy_stop = crossed_under(self._pc, max_drag, c, max_drag) or crossed_under(self._pc, min_drag, c, min_drag)
        dragon_sell = crossed_under(self._pc, max_drag, c, max_drag) or crossed_under(self._pc, min_drag, c, min_drag)
        dragon_sell_stop = crossed_over(self._pc, max_drag, c, max_drag) or crossed_over(self._pc, min_drag, c, min_drag)
        self._pc, self._psar_prev, self._vtx_prev = c, psar, vtx
        if dragon_buy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif dragon_buy_stop and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if dragon_sell:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        elif dragon_sell_stop and self.portfolio.is_net_short(iid):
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
            emit_order_sizing_rejection(self, reason=str(exc))
