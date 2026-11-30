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
STRATEGY_SLUG = "tv-3ema-vstop-b4d12"


class TripleEmaVstopB4d12Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 7
    ema_mid: PositiveInt = 12
    ema_long: PositiveInt = 21
    take_profit_pct: PositiveFloat = 0.04
    vstop_len: PositiveInt = 20
    vstop_factor: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TripleEmaVstopB4d12(Strategy):
    def __init__(self, config: TripleEmaVstopB4d12Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._ema3: float | None = None
        self._prev_ema1: float | None = None
        self._prev_ema2: float | None = None
        self._prev_ema3: float | None = None
        self._prev_close: float | None = None
        self._vstop = _VolStop(int(self.config.vstop_len), float(self.config.vstop_factor))
        self._entry = 0.0
        self._prev_stop: float | None = None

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
        self._closes.append(c)
        self._prev_ema1, self._prev_ema2, self._prev_ema3 = self._ema1, self._ema2, self._ema3
        self._ema1 = ema_step(self._ema1, c, int(self.config.ema_short))
        self._ema2 = ema_step(self._ema2, c, int(self.config.ema_mid))
        self._ema3 = ema_step(self._ema3, c, int(self.config.ema_long))
        stop, _ = self._vstop.update(c, h, l, self._prev_close)
        if (
            self._ema1 is None
            or self._ema2 is None
            or self._ema3 is None
            or self._prev_close is None
            or self._prev_ema1 is None
            or self._prev_ema2 is None
            or self._prev_ema3 is None
            or stop is None
        ):
            self._prev_close = c
            return
        pc = self._prev_close
        go_long = (
            crossed_over(pc, self._prev_ema1, c, self._ema1)
            and crossed_over(pc, self._prev_ema2, c, self._ema2)
            and crossed_over(pc, self._prev_ema3, c, self._ema3)
        )
        iid = self.config.instrument_id
        if self.portfolio.is_net_long(iid) and self._entry > 0:
            tp = self._entry * (1.0 + float(self.config.take_profit_pct))
            stop_exit = (
                self._prev_stop is not None
                and crossed_under(pc, self._prev_stop, c, stop)
            )
            if c > tp or stop_exit:
                self.close_all_positions(iid)
                self._entry = 0.0
        elif go_long and not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid):
            self._open(c, OrderSide.BUY)
            self._entry = c
        self._prev_stop = stop
        self._prev_close = c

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
