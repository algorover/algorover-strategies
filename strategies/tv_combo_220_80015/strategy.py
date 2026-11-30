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


class _Sma:
    def __init__(self, n: int) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.buf.maxlen:
            return None
        return sum(self.buf) / len(self.buf)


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
        self.value: float | None = None
        self.prev: float | None = None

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
        self.prev = self.value
        if lo == 0:
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._e12 = _Ema(fast)
        self._e26 = _Ema(slow)
        self._sig = _Ema(sig)
        self.line = self.signal = None
        self.hist: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None, float | None]:
        e12 = self._e12.update(c)
        e26 = self._e26.update(c)
        if e12 is None or e26 is None:
            return None, None, None
        self.line = e12 - e26
        sig = self._sig.update(self.line)
        if sig is None:
            return self.line, None, None
        self.signal = sig
        self.hist = self.line - sig
        return self.line, sig, self.hist


class _StochK:
    def __init__(self, length: int, smooth_k: int) -> None:
        self.length = length
        self._smooth = _Sma(smooth_k)
        self._hh: deque[float] = deque(maxlen=length)
        self._ll: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        self._hh.append(h)
        self._ll.append(l)
        if len(self._hh) < self.length:
            return None
        hh = max(self._hh)
        ll = min(self._ll)
        if hh == ll:
            raw = 50.0
        else:
            raw = 100.0 * (c - ll) / (hh - ll)
        return self._smooth.update(raw)


def session_minutes_ist(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Kolkata"))
    return dt.hour * 60 + dt.minute


def session_minutes_et(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute
STRATEGY_SLUG = "tv-combo-220-80015"


class Combo22080015Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_len: PositiveInt = 2
    ema_slow_len: PositiveInt = 20
    bpf_len: PositiveInt = 20
    bpf_delta: PositiveFloat = 0.5
    bpf_sell_zone: PositiveFloat = 5.0
    bpf_buy_zone: float = -5.0
    reverse: bool = False
    start_year: PositiveInt = 2005
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Combo22080015(Strategy):
    def __init__(self, config: Combo22080015Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ef = _Ema(int(config.ema_fast_len))
        self._es = _Ema(int(config.ema_slow_len))
        self._bp_hist: list[float] = [0.0, 0.0]
        self._hl2_hist: list[float] = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _bpf_sig(self, hl2: float) -> int:
        length = float(self.config.bpf_len)
        delta = float(self.config.bpf_delta)
        beta = math.cos(math.pi * (360.0 / length) / 180.0)
        gamma = 1.0 / math.cos(math.pi * (720.0 * delta / length) / 180.0)
        alpha = gamma - math.sqrt(max(gamma * gamma - 1.0, 0.0))
        prev1, prev2 = self._bp_hist[-1], self._bp_hist[-2]
        xp2 = self._hl2_hist[-3] if len(self._hl2_hist) >= 3 else hl2
        bp = 0.5 * (1 - alpha) * (hl2 - xp2) + beta * (1 + alpha) * prev1 - alpha * prev2
        self._bp_hist.append(bp)
        if bp > float(self.config.bpf_sell_zone):
            return 1
        if bp < float(self.config.bpf_buy_zone):
            return -1
        return 0

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        year = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).year
        if year < int(self.config.start_year):
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        hl2 = (h + l) / 2.0
        self._hl2_hist.append(hl2)
        ef = self._ef.update(c)
        es = self._es.update(c)
        if ef is None or es is None:
            return
        sig_ema = 1 if ef > es else (-1 if ef < es else 0)
        sig_bpf = self._bpf_sig(hl2)
        sig = sig_ema if sig_ema == sig_bpf and sig_ema != 0 else 0
        if self.config.reverse and sig != 0:
            sig = -sig
        if sig == 1:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif sig == -1:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        else:
            if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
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
