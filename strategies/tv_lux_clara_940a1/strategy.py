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
import random
from collections import deque
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    return sum(w) / length


def linreg_end(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    n = len(y)
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    num = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return y_mean
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._avg_g = _Rma(length)
        self._avg_l = _Rma(length)
        self._pc: float | None = None

    def update(self, x: float) -> float | None:
        if self._pc is None:
            self._pc = x
            return None
        ch = x - self._pc
        self._pc = x
        g = self._avg_g.update(max(ch, 0.0))
        lo = self._avg_l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / lo)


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


def stoch_self(series: list[float], length: int) -> float | None:
    if len(series) < length:
        return None
    w = series[-length:]
    hi, lo = max(w), min(w)
    if hi == lo:
        return 50.0
    return 100.0 * (w[-1] - lo) / (hi - lo)


def stoch_rsi_k(rsi_buf: deque[float], k_len: int, d_len: int) -> float | None:
    if len(rsi_buf) < k_len:
        return None
    raw = stoch_self(list(rsi_buf), k_len)
    if raw is None:
        return None
    return raw if d_len <= 1 else raw


def roc_pct(values: deque[float], n: int) -> float | None:
    if len(values) <= n:
        return None
    old = list(values)[-1 - n]
    if old == 0:
        return None
    return (values[-1] - old) / old * 100.0


class _VwapCum:
    def __init__(self) -> None:
        self.pv = 0.0
        self.vol = 0.0

    def update(self, tp: float, vol: float) -> float:
        if vol > 0:
            self.pv += tp * vol
            self.vol += vol
        return self.pv / self.vol if self.vol > 0 else tp


class _Smma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, src: float, sma_seed: float | None) -> float:
        if self.v is None:
            self.v = sma_seed if sma_seed is not None else src
        else:
            self.v = (self.v * (self.length - 1) + src) / self.length
        return self.v
STRATEGY_SLUG = "tv-lux-clara-940a1"


class LuxClara940a1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 8
    ema_slow: PositiveInt = 50
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class LuxClara940a1(Strategy):
    def __init__(self, config: LuxClara940a1Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ef = _Ema(int(config.ema_fast))
        self._es = _Ema(int(config.ema_slow))
        self._vwap = _VwapCum()
        self._prev_ef: float | None = None
        self._prev_es: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _in_session(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        mins = dt.hour * 60 + dt.minute
        return 7 * 60 + 30 <= mins <= 14 * 60 + 30

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        if not self._in_session(bar):
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume)
        vwap = self._vwap.update((h + l + c) / 3.0, v)
        ef = self._ef.update(c)
        es = self._es.update(c)
        if ef is None or es is None:
            return
        bull = es > vwap
        bear = es < vwap
        long_ent = self._prev_ef is not None and self._prev_es is not None and crossed_over(self._prev_ef, self._prev_es, ef, es) and bull
        short_ent = self._prev_ef is not None and self._prev_es is not None and crossed_under(self._prev_ef, self._prev_es, ef, es) and bear
        long_exit = crossed_under(self._prev_ef, self._prev_es, ef, es) if self._prev_ef is not None else False
        short_exit = crossed_over(self._prev_ef, self._prev_es, ef, es) if self._prev_ef is not None else False
        self._prev_ef, self._prev_es = ef, es
        if long_exit and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if short_exit and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        if long_ent:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if short_ent:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            if not self.portfolio.is_net_short(iid):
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
