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

from typing import Literal


def _ratio_in(v: float, lo: float, hi: float, tol: float) -> bool:
    return v >= lo - tol and v <= hi + tol

class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.n + 1)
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
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        gain = max(d, 0.0)
        loss = max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain = gain
            self.avg_loss = loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


def pivot_extreme(values: deque[float], left: int, right: int, want_high: bool) -> float | None:
    if len(values) < left + right + 1:
        return None
    vals = list(values)
    i = len(vals) - 1 - right
    if i < left:
        return None
    mid = vals[i]
    window = vals[i - left : i + right + 1]
    if want_high:
        return mid if mid == max(window) else None
    return mid if mid == min(window) else None


def _pattern_scores(ab: float, bc: float, cd: float, xd: float, tol: float) -> list[int]:
    g = sum(
        (
            1 if _ratio_in(ab, 0.618, 0.618, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 1.13, 1.618, tol) else 0,
            1 if _ratio_in(xd, 0.786, 0.786, tol) else 0,
        )
    )
    b = sum(
        (
            1 if _ratio_in(ab, 0.382, 0.5, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 1.618, 2.618, tol) else 0,
            1 if _ratio_in(xd, 0.886, 0.886, tol) else 0,
        )
    )
    f = sum(
        (
            1 if _ratio_in(ab, 0.786, 0.786, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 1.618, 2.618, tol) else 0,
            1 if _ratio_in(xd, 1.27, 1.618, tol) else 0,
        )
    )
    c = sum(
        (
            1 if _ratio_in(ab, 0.382, 0.618, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 2.24, 3.618, tol) else 0,
            1 if _ratio_in(xd, 1.618, 1.618, tol) else 0,
        )
    )
    return [g, b, f, c]
STRATEGY_SLUG = "tv-elder-bear-p29ao"


class ElderBearP29aoConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 13
    trigger: float = 0.0
    reverse: bool = False
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ElderBearP29ao(Strategy):
    def __init__(self, config: ElderBearP29aoConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema: float | None = None
        self._day_low: float | None = None
        self._day: int | None = None
        self._pos: int = 0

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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        day = bar.ts_event // 86_400_000_000_000
        if self._day != day:
            self._day_low = l
            self._day = day
        else:
            self._day_low = min(self._day_low or l, l)
        self._ema = ema_step(self._ema, c, int(self.config.ema_len))
        if self._ema is None or self._day_low is None:
            return
        bear = self._day_low - self._ema
        if bear > float(self.config.trigger):
            pos = 1
        elif bear < float(self.config.trigger):
            pos = -1
        else:
            pos = self._pos
        self._pos = pos
        sig = pos
        if self.config.reverse:
            sig = -pos if pos != 0 else 0
        iid = self.config.instrument_id
        flat = self.portfolio.is_flat(iid)
        if sig == 1 and flat:
            self._open(c, OrderSide.BUY)
        elif sig == -1 and flat:
            self._open(c, OrderSide.SELL)
        elif sig == 1 and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif sig == -1 and self.portfolio.is_net_long(iid):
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
