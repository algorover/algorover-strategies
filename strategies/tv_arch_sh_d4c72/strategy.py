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


def ohlc4(o: float, h: float, l: float, c: float) -> float:
    return (o + h + l + c) / 4.0


def typical_price(h: float, l: float, c: float) -> float:
    return (h + l + c) / 3.0


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
            return x
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _MacdEma:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self.fast = _Ema(fast)
        self.slow = _Ema(slow)
        self.sig = _Ema(signal)
        self.macd: float | None = None
        self.signal: float | None = None
        self.hist: float | None = None

    def update(self, close: float) -> tuple[float | None, float | None, float | None]:
        f = self.fast.update(close)
        s = self.slow.update(close)
        self.macd = f - s
        self.signal = self.sig.update(self.macd)
        self.hist = self.macd - self.signal
        return self.macd, self.signal, self.hist


class _AtrWilder:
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


class _VarMa:
    def __init__(self, length: int) -> None:
        self._alpha = 2.0 / (length + 1.0)
        self._sources: deque[float] = deque(maxlen=length + 1)
        self._ud: deque[float] = deque(maxlen=9)
        self._dd: deque[float] = deque(maxlen=9)
        self.value = 0.0
        self.initialized = False

    def update(self, src: float) -> float | None:
        prev = self._sources[-1] if self._sources else src
        self._sources.append(src)
        self._ud.append(max(src - prev, 0.0))
        self._dd.append(max(prev - src, 0.0))
        if len(self._ud) < 9:
            return None
        vud, vdd = sum(self._ud), sum(self._dd)
        denom = vud + vdd
        cmo = 0.0 if denom == 0.0 else (vud - vdd) / denom
        factor = self._alpha * abs(cmo)
        prev_var = self.value if self.initialized else src
        self.value = factor * src + (1.0 - factor) * prev_var
        self.initialized = True
        return self.value


def cci_value(hlc3_hist: list[float], length: int) -> float | None:
    if len(hlc3_hist) < length:
        return None
    window = hlc3_hist[-length:]
    m = sum(window) / length
    dev = sum(abs(x - m) for x in window) / length
    if dev == 0:
        return 0.0
    return (window[-1] - m) / (0.015 * dev)


def utc_minute_of_day(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute

STRATEGY_SLUG = "tv-arch-sh-d4c72"


class ArchShD4c72Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    session_start: PositiveInt = 9 * 60 + 45
    session_end: PositiveInt = 10 * 60 + 15
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ArchShD4c72(Strategy):
    def __init__(self, config: ArchShD4c72Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._session_hi: float | None = None
        self._session_lo: float | None = None
        self._hh: float | None = None
        self._hl: float | None = None
        self._prev_close = 0.0
        self._day_key: int | None = None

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
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = dt.year * 10000 + dt.month * 100 + dt.day
        if self._day_key != day_key:
            self._day_key = day_key
            self._hh = self._hl = None
        minute = utc_minute_of_day(bar.ts_event)
        in_sess = int(self.config.session_start) <= minute < int(self.config.session_end)
        if in_sess:
            self._session_hi = h if self._session_hi is None else max(self._session_hi, h)
            self._session_lo = l if self._session_lo is None else min(self._session_lo, l)
            self._hh, self._hl = self._session_hi, self._session_lo
        buy = self._hh is not None and self._prev_close <= self._hh < c
        sell = self._hl is not None and self._prev_close >= self._hl > c
        self._prev_close = c
        if buy and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        if sell and not self.portfolio.is_net_short(iid):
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
