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
from datetime import datetime, timezone


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def cci_tail(closes: deque[float], highs: deque[float], lows: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    tp = [(h + l + c) / 3.0 for h, l, c in zip(list(highs)[-length:], list(lows)[-length:], list(closes)[-length:])]
    sma = sum(tp) / length
    dev = sum(abs(x - sma) for x in tp) / length
    if dev == 0:
        return 0.0
    return (tp[-1] - sma) / (0.015 * dev)


def volume_percentile(vols: list[float], current: float) -> float | None:
    if not vols:
        return None
    valid = [v for v in vols if v == v]
    if not valid:
        return None
    return 100.0 * sum(1 for v in valid if v <= current) / len(valid)


class _EmaSeed:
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


class _RmaSeed:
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


class _VwapDay:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def step(self, day_key: str, tp: float, vol: float) -> float | None:
        if day_key != self._day:
            self._day = day_key
            self._pv = self._vol = 0.0
        if vol > 0:
            self._pv += tp * vol
            self._vol += vol
            self.value = self._pv / self._vol
        return self.value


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


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def crossed(a: float, b: float, pa: float, pb: float) -> bool:
    return pa <= pb and a > b


def crossed_under(a: float, b: float, pa: float, pb: float) -> bool:
    return pa >= pb and a < b


def _sticky_flip(iid, strategy, pos: int, c: float, reverse: bool) -> None:
    if reverse:
        pos = {-1: 1, 1: -1}.get(pos, pos)
    if pos == 1:
        if strategy.portfolio.is_net_short(iid):
            strategy.close_all_positions(iid, reduce_only=True)
        if (not strategy.portfolio.is_net_long(iid) and not strategy.portfolio.is_net_short(iid)):
            strategy._open(c, OrderSide.BUY)
    elif pos == -1:
        if strategy.portfolio.is_net_long(iid):
            strategy.close_all_positions(iid, reduce_only=True)
        if (not strategy.portfolio.is_net_long(iid) and not strategy.portfolio.is_net_short(iid)):
            strategy._open(c, OrderSide.SELL)
STRATEGY_SLUG = "tv-rand-long-rhna1"


class RandLongRhna1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    random_upper: PositiveInt = 7
    random_signal: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RandLongRhna1(Strategy):
    def __init__(self, config: RandLongRhna1Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._bar_i = 0
        self._stop_line: float | None = None
        self._take_line: float | None = None
        self._rng = random.Random(42)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        self._bar_i += 1
        if self._stop_line is not None and self._take_line is not None:
            if c < self._stop_line or c > self._take_line:
                if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                    self.close_all_positions(iid, reduce_only=True)
                self._stop_line = self._take_line = None
        r = self._rng.randint(0, int(self.config.random_upper))
        if r == int(self.config.random_signal) and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            sl = float(self.config.stop_loss_pct) / 100.0
            tp = float(self.config.take_profit_pct) / 100.0
            self._stop_line = c * (1.0 - sl)
            self._take_line = c * (1.0 + tp)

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
