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


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def vzo_step(prev_vd: float | None, prev_tv: float | None, c: float, pc: float, v: float, length: int):
    vd = v if c > pc else -v if c < pc else 0.0
    vd_ema = ema_step(prev_vd, vd, length)
    tv_ema = ema_step(prev_tv, v, length)
    if vd_ema is None or tv_ema is None or tv_ema == 0:
        return prev_vd, prev_tv, None
    return vd_ema, tv_ema, 100.0 * vd_ema / tv_ema
STRATEGY_SLUG = "tv-intr-mom-faecf"

class IntrMomFaecfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    rsi_len: PositiveInt = 14
    rsi_ob: PositiveFloat = 70.0
    rsi_os: PositiveFloat = 30.0
    stop_pct: PositiveFloat = 1.0
    tp_pct: PositiveFloat = 2.0
    sess_start: PositiveInt = 570
    sess_end: PositiveInt = 945
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0


class IntrMomFaecf(Strategy):
    def __init__(self, config: IntrMomFaecfConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ef = _Ema(int(config.ema_fast))
        self._es = _Ema(int(config.ema_slow))
        self._rsi = _Rsi(int(config.rsi_len))
        self._pv = self._vol = 0.0
        self._day = None
        self._pef = self._pes = None
        self._entry = None
        self._stop_price = self._tp_price = None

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
        h, l, c, v = bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double()
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if self._day != dt.date():
            self._day = dt.date()
            self._pv = self._vol = 0.0
        self._pv += ((h + l + c) / 3.0) * v
        self._vol += v
        vwap = self._pv / self._vol if self._vol > 0 else c
        ef = self._ef.update(c)
        es = self._es.update(c)
        rv = self._rsi.update(c)
        if None in (ef, es, rv) or self._pef is None or self._pes is None:
            self._pef, self._pes = ef, es
            return
        mins = utc_minutes(bar.ts_event)
        in_sess = int(self.config.sess_start) <= mins < int(self.config.sess_end)
        long_c = crossed_over(self._pef, self._pes, ef, es) and rv < float(self.config.rsi_ob) and c > vwap and in_sess
        short_c = crossed_under(self._pef, self._pes, ef, es) and rv > float(self.config.rsi_os) and c < vwap and in_sess
        if self._entry is not None:
            if self.portfolio.is_net_long(iid):
                if c <= (self._stop_price or 0) or (self._tp_price and c >= self._tp_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._stop_price = self._tp_price = None
            elif self.portfolio.is_net_short(iid):
                if c >= (self._stop_price or 1e18) or (self._tp_price and c <= self._tp_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._stop_price = self._tp_price = None
        if not in_sess and not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._stop_price = self._tp_price = None
        if long_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._stop_price = c * (1.0 - float(self.config.stop_pct) / 100.0)
            self._tp_price = c * (1.0 + float(self.config.tp_pct) / 100.0)
        elif short_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._stop_price = c * (1.0 + float(self.config.stop_pct) / 100.0)
            self._tp_price = c * (1.0 - float(self.config.tp_pct) / 100.0)
        self._pef, self._pes = ef, es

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
