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


def stdev_tail(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    window = values[-n:]
    mean = sum(window) / n
    return math.sqrt(sum((x - mean) ** 2 for x in window) / n)


class _Sma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.n:
            return None
        return sum(self.buf) / self.n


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
        self.n = n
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


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        f = self._fast.update(x)
        s = self._slow.update(x)
        if f is None or s is None:
            return None, None
        line = f - s
        sig = self._sig.update(line)
        if sig is None:
            return line, None
        self.line, self.signal = line, sig
        return line, sig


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


class _SupertrendNautilus:
    def __init__(self, mult: float, period: int) -> None:
        self._core = _Atr(period)
        self.mult = mult
        self.dir = 1
        self._up = self._dn = 0.0
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> int:
        atr = self._core.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None:
            self._pc = c
            return self.dir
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
        return self.dir


def utc_ymd(ts_ns: int) -> tuple[int, int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.year, dt.month, dt.day

def hcm_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Ho_Chi_Minh"))
    return dt.hour * 60 + dt.minute


def chicago_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/Chicago"))
    return dt.hour * 60 + dt.minute


def ny_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


class _Cci:
    def __init__(self, n: int) -> None:
        self.n = n
        self._hs: deque[float] = deque(maxlen=n)
        self._ls: deque[float] = deque(maxlen=n)
        self._cs: deque[float] = deque(maxlen=n)

    def update(self, h: float, l: float, c: float) -> float | None:
        tp = (h + l + c) / 3.0
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(tp)
        if len(self._cs) < self.n:
            return None
        tps = list(self._cs)
        sma = sum(tps) / self.n
        md = sum(abs(x - sma) for x in tps) / self.n
        if md == 0:
            return 0.0
        return (tp - sma) / (0.015 * md)


def awesome_oscillator(highs: deque[float], lows: deque[float], fast: int = 5, slow: int = 34) -> float | None:
    if len(highs) < slow:
        return None
    hl2 = [(h + l) / 2.0 for h, l in zip(list(highs), list(lows))]
    f = sum(hl2[-fast:]) / fast
    s = sum(hl2[-slow:]) / slow
    return f - s


def highest_tail(values: deque[float], n: int) -> float | None:
    if len(values) < n:
        return None
    return max(list(values)[-n:])


def lowest_tail(values: deque[float], n: int) -> float | None:
    if len(values) < n:
        return None
    return min(list(values)[-n:])
STRATEGY_SLUG = "tv-albt-mtf-79ee5"


class AlbtMtf79ee5Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    h1_bar_type: BarType
    fast_len: PositiveInt = 9
    slow_len: PositiveInt = 21
    rsi_len: PositiveInt = 14
    rsi_ob: PositiveFloat = 70.0
    rsi_os: PositiveFloat = 30.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class AlbtMtf79ee5(Strategy):
    def __init__(self, config: AlbtMtf79ee5Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _Ema(int(config.fast_len))
        self._slow = _Ema(int(config.slow_len))
        self._rsi = _Rsi(int(config.rsi_len))
        self._hf = _Ema(int(config.fast_len))
        self._hs = _Ema(int(config.slow_len))
        self._pf = self._ps = None
        self._stop_price = self._limit = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)
        self.request_bars(self.config.h1_bar_type, start=start)
        self.subscribe_bars(self.config.h1_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        iid = self.config.instrument_id
        if bar.bar_type == self.config.h1_bar_type:
            c = bar.close.as_double()
            self._hf.update(c)
            self._hs.update(c)
            return
        if bar.bar_type != self.config.bar_type:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        fast = self._fast.update(c)
        slow = self._slow.update(c)
        rsi = self._rsi.update(c)
        htf_up = self._hf.v is not None and self._hs.v is not None and self._hf.v > self._hs.v
        if fast is None or slow is None or rsi is None or self._pf is None or self._ps is None:
            self._pf, self._ps = fast, slow
            return
        long_c = crossed_over(self._pf, self._ps, fast, slow) and rsi < float(self.config.rsi_ob) and htf_up
        short_c = crossed_under(self._pf, self._ps, fast, slow) and rsi > float(self.config.rsi_os)
        if self.portfolio.is_net_long(iid) and self._stop_price and self._limit:
            if l <= self._stop_price or h >= self._limit:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit = None
        if self.portfolio.is_net_short(iid) and self._stop_price and self._limit:
            if h >= self._stop_price or l <= self._limit:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit = None
        if long_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._stop_price, self._limit = c * 0.985, c * 1.03
        elif short_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._stop_price, self._limit = c * 1.015, c * 0.97
        self._pf, self._ps = fast, slow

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
