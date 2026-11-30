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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def hma_close(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_tail([2.0 * w_half - w_full], sqrt_l)


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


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


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return cov / (sx * sy)


class _SmoothRng:
    def __init__(self, period: int, mult: float) -> None:
        self._av = _Ema(period)
        self._sm = _Ema(max(1, period * 2 - 1))
        self._mult = mult
        self._px: float | None = None

    def update(self, src: float) -> float | None:
        if self._px is None:
            self._px = src
            return None
        av = self._av.update(abs(src - self._px))
        self._px = src
        if av is None:
            return None
        sm = self._sm.update(av)
        if sm is None:
            return None
        return sm * self._mult


def calc_csf_step(prev_csf: float | None, src: float, length: int) -> float:
    sm = 2.0 / length
    prev = prev_csf if prev_csf is not None else src
    return (src - prev) * sm + prev
STRATEGY_SLUG = "tv-dec-bf-e6629"


class DecBfE6629Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    len1: PositiveInt = 31
    len2: PositiveInt = 20
    sig_len: PositiveInt = 9
    roc_len: PositiveInt = 30
    roc_pct: PositiveFloat = 7.0
    sl_pct: PositiveFloat = 2.0
    tp_pct: PositiveFloat = 5000.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class DecBfE6629(Strategy):
    def __init__(self, config: DecBfE6629Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: list[float] = []
        self._ohlc4: list[float] = []
        self._csf1: float | None = None
        self._csf2: float | None = None
        self._pmol_hist: list[float] = []
        self._sig = _Ema(int(config.sig_len))
        self._emaroc = _Ema(max(1, int(config.roc_len) // 2))
        self._last_long_t = 0.0
        self._last_short_t = 0.0
        self._pl_long_t = 0.0
        self._pl_short_t = 0.0
        self._bars_since_long = 0
        self._bars_since_short = 0
        self._entry: float | None = None
        self._in_long = False
        self._in_short = False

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
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        src = (o + h + l + c) / 4.0
        self._closes.append(c)
        self._ohlc4.append(src)
        if len(self._ohlc4) < 2:
            return
        ratio_i = (src / self._ohlc4[-2]) * 100.0 if self._ohlc4[-2] != 0 else 100.0
        self._csf1 = calc_csf_step(self._csf1, ratio_i - 100.0, int(self.config.len1))
        self._csf2 = calc_csf_step(self._csf2, 10.0 * self._csf1, int(self.config.len2))
        pmol = self._csf2
        pmols = self._sig.update(pmol)
        if pmols is None:
            return
        d = pmol - pmols
        rl = int(self.config.roc_len)
        if len(self._closes) <= rl:
            return
        roc = 100.0 * (c - self._closes[-1 - rl]) / self._closes[-1 - rl]
        emaroc = self._emaroc.update(roc)
        if emaroc is None:
            return
        thr = float(self.config.roc_pct) / 2.0
        moving = emaroc > thr or emaroc < -thr
        ts = float(bar.ts_event)
        long_c = d > 0 and moving
        short_c = d < 0 and moving
        prev_ll, prev_ls = self._last_long_t, self._last_short_t
        if long_c:
            self._last_long_t = ts
        if short_c:
            self._last_short_t = ts
        long_sig = prev_ll <= prev_ls and self._last_long_t > self._last_short_t
        short_sig = prev_ls <= prev_ll and self._last_short_t > self._last_long_t
        if long_sig:
            self._in_long, self._in_short = True, False
            self._bars_since_long = 0
            self._entry = o
        if short_sig:
            self._in_short, self._in_long = True, False
            self._bars_since_short = 0
            self._entry = o
        if self._in_long:
            self._bars_since_long += 1
        if self._in_short:
            self._bars_since_short += 1
        if long_c and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._in_long = True
            self._in_short = False
        if short_c and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._in_short = True
            self._in_long = False
        sl = float(self.config.sl_pct) / 100.0
        tp = float(self.config.tp_pct) / 100.0
        if self._entry is not None:
            if self.portfolio.is_net_long(iid) and self._bars_since_long > 0:
                stop = self._entry * (1.0 - sl)
                lim = self._entry * (1.0 + tp)
                if l <= stop or h >= lim:
                    self.close_all_positions(iid)
                    self._entry = None
                    self._in_long = False
            elif self.portfolio.is_net_short(iid) and self._bars_since_short > 0:
                stop = self._entry * (1.0 + sl)
                lim = self._entry * (1.0 - tp)
                if h >= stop or l <= lim:
                    self.close_all_positions(iid)
                    self._entry = None
                    self._in_short = False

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
