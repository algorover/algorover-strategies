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
STRATEGY_SLUG = "tv-bb-k-qngev"


class BbKQngevConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BbKQngev(Strategy):
    def __init__(self, config: BbKQngevConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._opens: deque[float] = deque(maxlen=8)
        self._highs: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=8)
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        n = int(self.config.bb_len)
        cs = list(self._closes)
        if len(cs) < n:
            return
        basis = sum(cs[-n:]) / n
        dev = stdev_tail(cs, n)
        if dev is None:
            return
        upper = basis + float(self.config.bb_mult) * dev
        lower = basis - float(self.config.bb_mult) * dev
        if len(self._opens) < 2:
            self._prev_lower = lower
            self._prev_upper = upper
            return
        o0, c0 = self._opens[-1], c
        o1, c1 = self._opens[-2], list(self._closes)[-2]
        bullish = o0 <= c1 and o0 < o1 and c0 > o1
        bearish = o0 >= c1 and o0 > o1 and c0 < o1
        rng = h - l
        body_hi = max(c, o)
        body_lo = min(c, o)
        up_sh = h - body_hi
        dn_sh = body_lo - l
        lus = up_sh > rng * 0.75
        lls = dn_sh > rng * 0.75
        cross_low = self._prev_lower is not None and list(self._lows)[-2] <= self._prev_lower and l > lower
        cross_up = self._prev_upper is not None and list(self._closes)[-2] <= self._prev_upper and c > upper
        exit_long = self._prev_upper is not None and c < upper * 0.9985 and list(self._closes)[-2] >= self._prev_upper
        exit_short = lower * 1.0015 > c and list(self._closes)[-2] <= lower * 1.0015
        if (bullish or lls) and cross_low and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        if ((not bullish) or lus) and cross_up and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and exit_long:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and exit_short:
            self.close_all_positions(iid, reduce_only=True)
        self._prev_lower = lower
        self._prev_upper = upper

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
