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


def ema_step(prev: float | None, x: float, length: int) -> float | None:
    if prev is None:
        return x
    alpha = 2.0 / (length + 1.0)
    return alpha * x + (1.0 - alpha) * prev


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


class _AtrRma:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None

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
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def swma_tail(values: list[float], length: int = 4) -> float | None:
    if len(values) < length:
        return None
    w = values[-length:]
    if length == 4:
        return (w[0] + 2 * w[1] + 2 * w[2] + w[3]) / 6.0
    return sum(w) / len(w)


def stoch_k(highs: list[float], lows: list[float], c: float, n: int) -> float | None:
    if len(highs) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (c - ll) / (hh - ll)


def cci_value(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    tp = [(h + l + c) / 3.0 for h, l, c in zip(highs[-n:], lows[-n:], closes[-n:])]
    m = sum(tp) / n
    md = sum(abs(x - m) for x in tp) / n
    if md == 0:
        return 0.0
    return (tp[-1] - m) / (0.015 * md)


def mfi_value(highs: list[float], lows: list[float], closes: list[float], vols: list[float], n: int) -> float | None:
    if len(closes) < n + 1:
        return None
    pos = neg = 0.0
    for i in range(-n, 0):
        tp = (highs[i] + lows[i] + closes[i]) / 3.0
        tp1 = (highs[i - 1] + lows[i - 1] + closes[i - 1]) / 3.0
        raw = tp * vols[i]
        if tp > tp1:
            pos += raw
        elif tp < tp1:
            neg += raw
    if neg == 0:
        return 100.0
    if pos == 0:
        return 0.0
    return 100.0 - 100.0 / (1.0 + pos / neg)


def vwma_tail(closes: list[float], vols: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    c = closes[-n:]
    v = vols[-n:]
    dv = sum(v)
    return sum(ci * vi for ci, vi in zip(c, v)) / dv if dv else None


def midpoint(highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n:
        return None
    return (max(highs[-n:]) + min(lows[-n:])) / 2.0
STRATEGY_SLUG = "tv-kelt-gc-55d2b"


class KeltGc55d2bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_len: PositiveInt = 21
    entry_atr: PositiveFloat = 1.0
    profit_mult: PositiveFloat = 4.0
    exit_atr: float = -1.0
    ma_short: PositiveInt = 50
    ma_long: PositiveInt = 200
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class KeltGc55d2b(Strategy):
    def __init__(self, config: KeltGc55d2bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._atr21 = _AtrRma(int(config.ma_len))
        self._atr10 = _AtrRma(10)
        self._ema20 = _Ema(20)
        self._ema50 = _Ema(int(config.ma_short))
        self._ema200 = _Ema(int(config.ma_long))
        self._prev_c: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        a21 = self._atr21.update(h, l, c)
        a10 = self._atr10.update(h, l, c)
        basis = sma_tail(list(self._closes), int(self.config.ma_len))
        e20 = self._ema20.update(c)
        e50 = self._ema50.update(c)
        e200 = self._ema200.update(c)
        if None in (a21, a10, basis, e20, e50, e200) or self._prev_c is None:
            self._prev_c = c
            return
        entry_long = basis + float(self.config.entry_atr) * a10
        entry_short = basis - float(self.config.entry_atr) * a10
        long_cross = self._prev_c <= entry_long and c > entry_long
        short_cross = self._prev_c >= entry_short and c < entry_short
        golden_long = e50 > e200
        golden_short = e50 < e200
        take_l = basis + float(self.config.profit_mult) * a21
        stop_l = basis + float(self.config.exit_atr) * a21
        take_s = basis - float(self.config.profit_mult) * a21
        stop_s = basis - float(self.config.exit_atr) * a21
        if long_cross and golden_long and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
        if short_cross and golden_short and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and (c > take_l or c < stop_l):
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and (c < take_s or c > stop_s):
            self.close_all_positions(iid, reduce_only=True)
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
