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


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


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


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def tz_minutes(ts_ns: int, tz_name: str) -> tuple[int, int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo(tz_name))
    return dt.year * 10000 + dt.month * 100 + dt.day, dt.hour * 60 + dt.minute, dt.hour


def ny_rth(bar_ts: int) -> tuple[bool, bool]:
    dt = datetime.fromtimestamp(bar_ts / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    mins = dt.hour * 60 + dt.minute
    rth = (dt.hour > 9 or (dt.hour == 9 and dt.minute >= 30)) and mins < 16 * 60
    on = not rth and (dt.hour >= 18 or dt.hour < 9 or (dt.hour == 9 and dt.minute < 30))
    return rth, on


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
STRATEGY_SLUG = "tv-mf-sys-b020b"

class MfSysB020bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 21
    ema_slow: PositiveInt = 50
    vol_len: PositiveInt = 20
    atr_len: PositiveInt = 14
    brk_len: PositiveInt = 20
    swing_len: PositiveInt = 10
    rr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class MfSysB020b(Strategy):
    def __init__(self, config: MfSysB020bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._e21 = _Ema(int(config.ema_fast))
        self._e50 = _Ema(int(config.ema_slow))
        self._obv = _Ema(5)
        self._obv_ma = _Ema(int(config.vol_len))
        self._atr = _Atr(int(config.atr_len))
        self._vols: deque[float] = deque(maxlen=int(config.vol_len))
        self._highs: deque[float] = deque(maxlen=int(config.brk_len) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.swing_len))
        self._obv_raw = 0.0
        self._prev_c: float | None = None
        self._vwap = _SessionVwap()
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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume.as_double()) if bar.volume else 1.0
        day, _, _ = tz_minutes(bar.ts_event, "UTC")
        hlc3 = (h + l + c) / 3.0
        self._vwap.update(day, hlc3, v)
        e21 = self._e21.update(c)
        e50 = self._e50.update(c)
        if self._prev_c is not None:
            if c > self._prev_c:
                self._obv_raw += v
            elif c < self._prev_c:
                self._obv_raw -= v
        obv = self._obv.update(self._obv_raw)
        obv_ma = self._obv_ma.update(obv if obv is not None else self._obv_raw)
        atr = self._atr.update(h, l, c)
        self._vols.append(v)
        self._highs.append(h)
        self._lows.append(l)
        vol_ma = sma_tail(list(self._vols), int(self.config.vol_len))
        if e21 is None or e50 is None or obv is None or obv_ma is None or atr is None or vol_ma is None:
            self._prev_c = c
            return
        prev_hi = highest_tail(list(self._highs)[:-1], int(self.config.brk_len)) if len(self._highs) > int(self.config.brk_len) else None
        breakout = prev_hi is not None and c > prev_hi and v > vol_ma * 1.2
        trend = e21 > e50
        entry = breakout and trend and obv > obv_ma
        swing = lowest_tail(list(self._lows), int(self.config.swing_len))
        if self.portfolio.is_net_long(iid) and self._stop_price is not None:
            if l <= self._stop_price or c >= (self._tp_price or 1e18):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        elif entry and self.portfolio.is_flat(iid) and swing is not None:
            stop = min(swing, e50) - atr * 0.5
            risk = c - stop
            if risk > 0:
                self._open(c, OrderSide.BUY)
                self._stop_price = stop
                self._tp_price = c + risk * float(self.config.rr_mult)
        self._prev_c = c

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
