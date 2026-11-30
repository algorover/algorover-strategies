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
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt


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


def alma_tail(values: list[float], length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = offset * (length - 1)
    s = length / max(sigma, 1e-12)
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0.0:
        return None
    return total / norm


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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.v: float | None = None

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
            self.v = 100.0
        else:
            rs = g / lo
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


class _Dmi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tr = self._pdm = self._mdm = 0.0
        self._adx_seed: list[float] = []
        self.di_plus = self.di_minus = self.adx = 0.0
        self._ready = False
        self._ph = self._pl = self._pc = None

    def update(self, h: float, l: float, c: float) -> bool:
        if self._pc is None:
            self._ph, self._pl, self._pc = h, l, c
            return False
        ph, pl, pc = self._ph, self._pl, self._pc
        self._ph, self._pl, self._pc = h, l, c
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if self._tr == 0.0:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            return False
        self._tr = self._tr - self._tr / self.n + tr
        self._pdm = self._pdm - self._pdm / self.n + pdm
        self._mdm = self._mdm - self._mdm / self.n + mdm
        if self._tr == 0:
            return self._ready
        self.di_plus = 100.0 * self._pdm / self._tr
        self.di_minus = 100.0 * self._mdm / self._tr
        dx = abs(self.di_plus - self.di_minus) / max(self.di_plus + self.di_minus, 1e-12) * 100.0
        self._adx_seed.append(dx)
        if len(self._adx_seed) < self.n:
            return False
        self.adx = sum(self._adx_seed[-self.n :]) / self.n
        self._ready = True
        return True


class _SessionVwap:
    def __init__(self) -> None:
        self._day = None
        self._pv = self._vol = 0.0

    def update(self, day_key: int, hlc3: float, vol: float) -> float | None:
        if self._day != day_key:
            self._day = day_key
            self._pv = self._vol = 0.0
        if vol <= 0:
            vol = 1.0
        self._pv += hlc3 * vol
        self._vol += vol
        return self._pv / self._vol if self._vol else None


def tz_day_min(ts_ns: int, tz_name: str) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo(tz_name))
    return dt.year * 10000 + dt.month * 100 + dt.day, dt.hour * 60 + dt.minute


def ny_rth_minutes(bar_ts: int) -> tuple[int, int, bool]:
    dt = datetime.fromtimestamp(bar_ts / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    day_key = dt.year * 10000 + dt.month * 100 + dt.day
    mins = dt.hour * 60 + dt.minute
    in_rth = mins >= 570 and mins < 960
    return day_key, mins, in_rth
STRATEGY_SLUG = "tv-wai-gua-uj6tj"


class WaiGuaUj6tjConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    len_fast_lo: PositiveInt = 5
    len_fast_hi: PositiveInt = 25
    len_slow_lo: PositiveInt = 28
    len_slow_hi: PositiveInt = 72
    tp_pct: PositiveFloat = 0.03
    sl_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class WaiGuaUj6tj(Strategy):
    def __init__(self, config: WaiGuaUj6tjConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ef1 = _Ema(int(config.len_fast_lo))
        self._ef11 = _Ema(int(config.len_fast_hi))
        self._es1 = _Ema(int(config.len_slow_lo))
        self._es16 = _Ema(int(config.len_slow_hi))
        self._xup = self._xdn = self._fup = self._fdn = self._sup = self._sdn = 0
        self._ef1p = self._ef11p = self._es1p = self._es16p = None
        self._emafastp = self._emaslowp = None
        self._entry = None
        self._peak = self._trough = None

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
        c = bar.close.as_double()
        h, l = bar.high.as_double(), bar.low.as_double()
        ef1 = self._ef1.update(c)
        ef11 = self._ef11.update(c)
        es1 = self._es1.update(c)
        es16 = self._es16.update(c)
        if None in (ef1, ef11, es1, es16):
            return
        emafast = (ef1 + ef11) / 2.0
        emaslow = (es1 + es16) / 2.0
        ef1p, ef11p, es1p, es16p = self._ef1p, self._ef11p, self._es1p, self._es16p
        emafastp, emaslowp = self._emafastp, self._emaslowp
        self._ef1p, self._ef11p, self._es1p, self._es16p = ef1, ef11, es1, es16
        self._emafastp, self._emaslowp = emafast, emaslow
        if emafastp is None or emaslowp is None:
            return
        gap = emafast - emaslow
        gap_p = emafastp - emaslowp
        self._xup = self._xup + 1 if gap > 0 and gap > gap_p else 0
        self._xdn = self._xdn + 1 if gap < 0 and gap < gap_p else 0
        fg = ef1 - ef11
        fg_p = (ef1p - ef11p) if ef1p is not None and ef11p is not None else 0.0
        sg = es1 - es16
        sg_p = (es1p - es16p) if es1p is not None and es16p is not None else 0.0
        self._fup = self._fup + 1 if fg > 0 and fg > fg_p else 0
        self._fdn = self._fdn + 1 if fg < 0 and fg < fg_p else 0
        self._sup = self._sup + 1 if sg > 0 and sg > sg_p else 0
        self._sdn = self._sdn + 1 if sg < 0 and sg < sg_p else 0
        buy = self._xup >= 2 and self._sup >= 2 and self._fup >= 2
        sell = self._xdn >= 2 and self._sdn >= 2 and self._fdn >= 2
        tp = float(self.config.tp_pct)
        sl = float(self.config.sl_pct)
        if self.portfolio.is_net_long(iid) and self._entry:
            self._peak = h if self._peak is None else max(self._peak, h)
            if l <= self._entry * (1.0 - sl) or (self._peak >= self._entry * (1.0 + tp) and l <= self._peak * (1.0 - tp * 0.5)):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._peak = None
        if self.portfolio.is_net_short(iid) and self._entry:
            self._trough = l if self._trough is None else min(self._trough, l)
            if h >= self._entry * (1.0 + sl) or (self._trough <= self._entry * (1.0 - tp) and h >= self._trough * (1.0 + tp * 0.5)):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._trough = None
        if buy and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            self._peak = h
            self._xup = self._sup = self._fup = 0
            self._open(c, OrderSide.BUY)
        elif sell and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            self._trough = l
            self._xdn = self._sdn = self._fdn = 0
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
