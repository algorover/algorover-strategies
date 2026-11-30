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


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def linreg_end(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    x = list(range(length))
    n = length
    sx, sy = sum(x), sum(y)
    sxx = sum(i * i for i in x)
    sxy = sum(i * j for i, j in zip(x, y))
    denom = n * sxx - sx * sx
    if denom == 0:
        return y[-1]
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    return intercept + slope * (length - 1)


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


class _Rsi:
    def __init__(self, length: int) -> None:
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


class _Atr:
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

STRATEGY_SLUG = "tv-ret-disp-33015"


class RetDisp33015Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    window: PositiveInt = 50
    sma_len: PositiveInt = 20
    rsi_len: PositiveInt = 14
    tp_pct: PositiveFloat = 5.0
    sl_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RetDisp33015(Strategy):
    def __init__(self, config: RetDisp33015Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._prev_x: deque[float] = deque(maxlen=128)
        self._prev_y: deque[float] = deque(maxlen=128)
        self._rsi = _Rsi(int(config.rsi_len))
        self._prev_rsi: float | None = None
        self._tp: float | None = None
        self._sl: float | None = None
        self._mode: str | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _dominant(self) -> tuple[int, bool, bool]:
        px = list(self._prev_x)
        py = list(self._prev_y)
        if not px:
            return 0, False, False
        c1 = c2 = c3 = c4 = 0
        for x, y in zip(px, py):
            if x >= 0 and y >= 0:
                c1 += 1
            elif x < 0 and y >= 0:
                c2 += 1
            elif x < 0 and y < 0:
                c3 += 1
            else:
                c4 += 1
        counts = [c1, c2, c3, c4]
        dom = int(max(range(4), key=lambda i: counts[i]) + 1)
        trend = dom == 1
        mean_rev = dom == 2
        no_trade = dom in (3, 4)
        return dom, trend and not no_trade, mean_rev and not no_trade

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h, l = bar.high.as_double(), bar.low.as_double()
        self._closes.append(c)
        if len(self._closes) < 3:
            return
        cs = list(self._closes)
        prev_ret = (cs[-2] - cs[-3]) / cs[-3] * 100.0 if cs[-3] else 0.0
        cur_ret = (cs[-1] - cs[-2]) / cs[-2] * 100.0 if cs[-2] else 0.0
        self._prev_x.append(prev_ret)
        self._prev_y.append(cur_ret)
        w = int(self.config.window)
        if len(self._prev_x) > w:
            self._prev_x.popleft()
            self._prev_y.popleft()
        _, trend_ok, mean_ok = self._dominant()
        sma = sum(cs[-int(self.config.sma_len) :]) / int(self.config.sma_len) if len(cs) >= int(self.config.sma_len) else None
        rsi = self._rsi.update(c)
        prev_rsi = self._prev_rsi
        self._prev_rsi = rsi
        if self.portfolio.is_net_long(iid) and self._tp and self._sl:
            if h >= self._tp or l <= self._sl:
                self.close_all_positions(iid, reduce_only=True)
                self._tp = self._sl = self._mode = None
        if sma is None or rsi is None:
            return
        if not self.portfolio.is_net_long(iid):
            if trend_ok and c > cs[-2] and c > sma:
                self._open(c, OrderSide.BUY)
                self._mode = "trend"
                self._tp = c * (1.0 + float(self.config.tp_pct) / 100.0)
                self._sl = c * (1.0 - float(self.config.sl_pct) / 100.0)
            elif mean_ok and prev_rsi is not None and crossed_under(prev_rsi, 35.0, rsi, 35.0):
                self._open(c, OrderSide.BUY)
                self._mode = "mean"
                self._tp = c * (1.0 + float(self.config.tp_pct) / 100.0)
                self._sl = c * (1.0 - float(self.config.sl_pct) / 100.0)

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
