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


class _EhlersSmoothedRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=4)
        self._prev_x: float | None = None
        self._ups: deque[float] = deque(maxlen=length)
        self._downs: deque[float] = deque(maxlen=length)
        self.value = 0.0

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < 4:
            return None
        cs = list(self._closes)
        x = (cs[-1] + 2 * cs[-2] + 2 * cs[-3] + cs[-4]) / 6.0
        up = down = 0.0
        if self._prev_x is not None:
            if x > self._prev_x:
                up = x - self._prev_x
            elif x < self._prev_x:
                down = self._prev_x - x
        self._prev_x = x
        self._ups.append(up)
        self._downs.append(down)
        if len(self._ups) < self.length:
            return None
        cu, cd = sum(self._ups), sum(self._downs)
        self.value = cu / (cu + cd) if cu + cd else 0.0
        return self.value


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
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


def vwma_tail(prices: deque[float], vols: deque[float], length: int) -> float | None:
    if len(prices) < length:
        return None
    ps = list(prices)[-length:]
    vs = list(vols)[-length:]
    denom = sum(vs)
    if denom <= 0:
        return None
    return sum(p * v for p, v in zip(ps, vs)) / denom


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / len(window)
    return math.sqrt(sum((x - mean) ** 2 for x in window) / len(window))


def linreg_ab(y: deque[float], x: deque[float], length: int) -> tuple[float, float] | None:
    if len(y) < length:
        return None
    ys = list(y)[-length:]
    xs = list(x)[-length:]
    n = float(length)
    ybar = sum(ys) / n
    xbar = sum(xs) / n
    num = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(xs, ys))
    den = sum((xi - xbar) ** 2 for xi in xs)
    if den == 0:
        return None
    b = num / den
    return ybar - b * xbar, b
STRATEGY_SLUG = "tv-pin-eng-7e655"


class PinEng7e655Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_rr: PositiveFloat = 5.0
    short_rr: PositiveFloat = 4.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class PinEng7e655(Strategy):
    def __init__(self, config: PinEng7e655Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._po: float | None = None
        self._pc: float | None = None
        self._wait_bull = False
        self._wait_bear = False
        self._prev_wait_bull = False
        self._prev_wait_bear = False
        self._sig_high: float | None = None
        self._sig_low: float | None = None
        self._prev_sig_high: float | None = None
        self._prev_sig_low: float | None = None
        self._stop_price: float | None = None
        self._tp_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        body = abs(c - o)
        upper, lower = h - max(o, c), min(o, c) - l
        is_bull_eng = is_bear_eng = False
        if self._po is not None and self._pc is not None:
            is_bull_eng = c > o and self._pc < self._po and c > self._po and o < self._pc
            is_bear_eng = c < o and self._pc > self._po and c < self._po and o > self._pc
        is_bull = (lower > body * 2 and upper < body * 0.5) or is_bull_eng
        is_bear = (upper > body * 2 and lower < body * 0.5) or is_bear_eng
        self._po, self._pc = o, c
        if self.portfolio.is_net_long(iid) and self._stop_price and self._tp_price:
            if l <= self._stop_price or h >= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price and self._tp_price:
            if h >= self._stop_price or l <= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            if self._prev_wait_bull and self._prev_sig_high and h > self._prev_sig_high:
                stop = self._prev_sig_low if self._prev_sig_low is not None else l
                risk = self._prev_sig_high - stop
                if risk > 0:
                    self._open(c, OrderSide.BUY)
                    self._stop_price, self._tp_price = stop, self._prev_sig_high + risk * float(self.config.long_rr)
                self._wait_bull = False
            if self._prev_wait_bear and self._prev_sig_low and l < self._prev_sig_low:
                stop = self._prev_sig_high if self._prev_sig_high is not None else h
                risk = stop - self._prev_sig_low
                if risk > 0:
                    self._open(c, OrderSide.SELL)
                    self._stop_price, self._tp_price = stop, self._prev_sig_low - risk * float(self.config.short_rr)
                self._wait_bear = False
        if is_bull:
            self._wait_bull, self._wait_bear, self._sig_high, self._sig_low = True, False, h, l
        if is_bear:
            self._wait_bear, self._wait_bull, self._sig_high, self._sig_low = True, False, h, l
        if self._wait_bull and not is_bull:
            self._wait_bull = False
        if self._wait_bear and not is_bear:
            self._wait_bear = False
        self._prev_wait_bull, self._prev_wait_bear = self._wait_bull, self._wait_bear
        self._prev_sig_high, self._prev_sig_low = self._sig_high, self._sig_low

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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
