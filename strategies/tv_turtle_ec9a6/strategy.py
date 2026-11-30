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


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[i] for i in range(length)) / denom


def percentrank_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    cur = window[-1]
    rank = sum(1 for x in window if x <= cur)
    return 100.0 * rank / length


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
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


class _SupertrendTv:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _Atr(period)
        self._upper = 0.0
        self._lower = 0.0
        self._dir = 1

    def update(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None
        hl2 = (h + l) / 2.0
        basic_upper = hl2 + self.factor * atr
        basic_lower = hl2 - self.factor * atr
        if self._dir == -1:
            self._lower = max(basic_lower, self._lower) if self._lower else basic_lower
            if c < self._lower:
                self._dir = 1
                self._upper = basic_upper
        else:
            self._upper = min(basic_upper, self._upper) if self._upper else basic_upper
            if c > self._upper:
                self._dir = -1
                self._lower = basic_lower
        st = self._lower if self._dir == -1 else self._upper
        return st, self._dir


# Lunar new year start (UTC) and month lengths from Pine 2020-2026 tables.
_LUNAR_STARTS = {
    2020: datetime(2020, 1, 24, 15, 0, tzinfo=timezone.utc),
    2021: datetime(2021, 2, 11, 15, 0, tzinfo=timezone.utc),
    2022: datetime(2022, 1, 31, 15, 0, tzinfo=timezone.utc),
    2023: datetime(2023, 1, 21, 15, 0, tzinfo=timezone.utc),
    2024: datetime(2024, 2, 9, 15, 0, tzinfo=timezone.utc),
    2025: datetime(2025, 1, 28, 15, 0, tzinfo=timezone.utc),
    2026: datetime(2026, 2, 16, 15, 0, tzinfo=timezone.utc),
}
_LUNAR_MONTHS = {
    2020: [29, 30, 29, 30, 29, 30, 29, 30, 29, 30, 30, 29],
    2021: [30, 29, 30, 29, 30, 29, 30, 29, 30, 29, 30, 30],
    2022: [29, 30, 29, 30, 29, 30, 29, 30, 30, 29, 30, 29],
    2023: [30, 29, 30, 29, 30, 29, 30, 30, 29, 30, 29, 30],
    2024: [30, 29, 30, 29, 30, 29, 30, 29, 30, 29, 30, 30, 29],
    2025: [29, 30, 29, 30, 29, 30, 29, 30, 30, 29, 30, 29],
    2026: [30, 29, 30, 29, 30, 29, 30, 30, 29, 30, 29, 30],
}


def lunar_day_of_month(ts_ns: int) -> int | None:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    year = dt.year
    if year not in _LUNAR_STARTS:
        return None
    start = _LUNAR_STARTS[year]
    days_since = int((dt - start).total_seconds() // 86400)
    if days_since < 0:
        return None
    months = _LUNAR_MONTHS[year]
    cum = 0
    for mlen in months:
        if days_since < cum + mlen:
            return days_since - cum + 1
        cum += mlen
    return None
STRATEGY_SLUG = "tv-turtle-ec9a6"


class TurtleEc9a6Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enter_len: PositiveInt = 20
    exit_len: PositiveInt = 10
    atr_len: PositiveInt = 20
    atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TurtleEc9a6(Strategy):
    def __init__(self, config: TurtleEc9a6Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=int(config.enter_len) + 4)
        self._lows: deque[float] = deque(maxlen=int(config.enter_len) + 4)
        self._atr = _Atr(int(config.atr_len))
        self._entry: float | None = None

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
        self._highs.append(h)
        self._lows.append(l)
        el, xl = int(self.config.enter_len), int(self.config.exit_len)
        if len(self._highs) < el + 2:
            return
        atr = self._atr.update(h, l, c)
        hs = list(self._highs)
        ls = list(self._lows)
        fast_l = max(hs[-(el + 1) : -1])
        fast_s = min(ls[-(el + 1) : -1])
        fast_lc = min(ls[-(xl + 1) : -1]) if len(ls) >= xl + 2 else None
        fast_sc = max(hs[-(xl + 1) : -1]) if len(hs) >= xl + 2 else None
        if atr is None:
            return
        stop_dist = float(self.config.atr_mult) * atr
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            if h >= fast_l:
                self._open(c, OrderSide.BUY)
                self._entry = c
            elif l <= fast_s:
                self._open(c, OrderSide.SELL)
                self._entry = c
        elif self.portfolio.is_net_long(iid) and self._entry is not None and fast_lc is not None:
            init_stop = self._entry - stop_dist
            eff = max(init_stop, fast_lc)
            if l <= eff:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        elif self.portfolio.is_net_short(iid) and self._entry is not None and fast_sc is not None:
            init_stop = self._entry + stop_dist
            eff = min(init_stop, fast_sc)
            if h >= eff:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None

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
