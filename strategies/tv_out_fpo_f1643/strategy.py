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


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 1
        self._ready = False

    def update(self, h: float, l: float) -> float | None:
        if not self._ready:
            self.psar = l
            self.ep = h
            self.trend = 1
            self._ready = True
            return self.psar
        prev_psar = self.psar
        if self.trend == 1:
            self.psar = min(prev_psar + self.af * (self.ep - prev_psar), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev_psar - self.af * (prev_psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar


class _VolStop:
    def __init__(self, atr_len: int, factor: float) -> None:
        self.atr_len = atr_len
        self.factor = factor
        self._tr: deque[float] = deque(maxlen=atr_len + 4)
        self.max_v = 0.0
        self.min_v = 0.0
        self.uptrend = True
        self.stop = 0.0
        self._seeded = False

    def _atr(self) -> float | None:
        if len(self._tr) < self.atr_len:
            return None
        return sum(list(self._tr)[-self.atr_len :]) / self.atr_len

    def update(self, src: float, h: float, l: float, prev_c: float | None) -> tuple[float | None, bool]:
        if prev_c is None:
            tr = h - l
        else:
            tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
        self._tr.append(tr)
        atr_m = (self._atr() or tr) * self.factor
        if not self._seeded:
            self.max_v = src
            self.min_v = src
            self.stop = src
            self._seeded = True
            return self.stop, self.uptrend
        prev_uptrend = self.uptrend
        self.max_v = max(self.max_v, src)
        self.min_v = min(self.min_v, src)
        if self.uptrend:
            self.stop = max(self.stop, self.max_v - atr_m)
        else:
            self.stop = min(self.stop, self.min_v + atr_m)
        self.uptrend = src - self.stop >= 0.0
        if self.uptrend != prev_uptrend:
            self.max_v = src
            self.min_v = src
            self.stop = self.max_v - atr_m if self.uptrend else self.min_v + atr_m
        return self.stop, self.uptrend


def rsi_tail(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    gains = losses = 0.0
    window = list(closes)[-(length + 1) :]
    for i in range(1, len(window)):
        d = window[i] - window[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    if gains == 0:
        return 0.0
    rs = gains / losses
    return 100.0 - 100.0 / (1.0 + rs)


def macd_hist_delta(closes: deque[float], fast: int, slow: int, sig: int) -> tuple[float | None, float | None]:
    ema_f: float | None = None
    ema_s: float | None = None
    sig_v: float | None = None
    deltas: list[float] = []
    for c in closes:
        ema_f = ema_step(ema_f, c, fast)
        ema_s = ema_step(ema_s, c, slow)
        if ema_f is None or ema_s is None:
            continue
        macd = ema_f - ema_s
        sig_v = ema_step(sig_v, macd, sig)
        if sig_v is None:
            continue
        deltas.append(macd - sig_v)
    if len(deltas) < 2:
        return None, None
    return deltas[-2], deltas[-1]
STRATEGY_SLUG = "tv-out-fpo-f1643"


class OutFpoF1643Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    min_body_ratio: PositiveFloat = 2.0
    atr_len: PositiveInt = 14
    buffer_multi: PositiveFloat = 2.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class OutFpoF1643(Strategy):
    def __init__(self, config: OutFpoF1643Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=4)
        self._tr: deque[float] = deque(maxlen=32)
        self._entry = 0.0
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _atr(self) -> float | None:
        n = int(self.config.atr_len)
        if len(self._tr) < n:
            return None
        return sum(list(self._tr)[-n:]) / n

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        prev_c = self._bars[-1][3] if self._bars else None
        if prev_c is not None:
            tr = max(h - l, abs(h - prev_c), abs(l - prev_c))
            self._tr.append(tr)
        iid = self.config.instrument_id
        if len(self._bars) < 2:
            self._bars.append((o, h, l, c))
            return
        _, h1, l1, c1 = self._bars[-1]
        body = abs(c - o)
        body_prev = abs(c1 - o)
        outside = h > h1 and l < l1
        down_close = c < l1
        up_close = c > h1
        big = body > body_prev * float(self.config.min_body_ratio)
        long_sig = outside and down_close and big
        short_sig = outside and up_close and big
        atr_v = self._atr()
        buffer_v = (atr_v or (h - l)) * float(self.config.buffer_multi)
        if self.portfolio.is_net_long(iid) and self._entry > 0:
            if l <= self._stop_price:
                self.close_all_positions(iid)
                self._entry = 0.0
            elif c > self._entry:
                self.close_all_positions(iid)
                self._entry = 0.0
        elif self.portfolio.is_net_short(iid) and self._entry > 0:
            if h >= self._stop_price:
                self.close_all_positions(iid)
                self._entry = 0.0
            elif c < self._entry:
                self.close_all_positions(iid)
                self._entry = 0.0
        if long_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_price = l - buffer_v
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif short_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_price = h + buffer_v
            self._open(c, OrderSide.SELL)
            self._entry = c
        self._bars.append((o, h, l, c))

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
