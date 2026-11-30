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


class _Sma:
    @staticmethod
    def tail(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        window = list(values)[-length:]
        return sum(window) / length


class _Cci:
    def __init__(self, length: int) -> None:
        self._len = length
        self._closes: deque[float] = deque(maxlen=length)

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < self._len:
            return None
        window = list(self._closes)
        ma = sum(window) / len(window)
        dev = sum(abs(v - ma) for v in window) / len(window)
        if dev <= 0:
            return 0.0
        return (close - ma) / (0.015 * dev)


def stoch_series(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 0.0
    return 100.0 * (window[-1] - lo) / (hi - lo)


def stoch_hlc(highs: deque[float], lows: deque[float], closes: deque[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    h = max(list(highs)[-n:])
    l = min(list(lows)[-n:])
    c = closes[-1]
    if h == l:
        return 0.0
    return 100.0 * (c - l) / (h - l)


class _MacdDelta:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None
        self.delta: float | None = None
        self._prev_line: float | None = None
        self._prev_sig: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None, float | None]:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return None, None, None
        line = f - s
        sig = self._sig.update(line)
        if sig is None:
            self.line = line
            return line, None, None
        self.line, self.signal = line, sig
        self.delta = line - sig
        return line, sig, self.delta


class _Stc:
    def __init__(self, fast: int, slow: int, cycle: int, d1: int, d2: int) -> None:
        self._cycle = cycle
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._d1 = _Ema(d1)
        self._d2 = _Ema(d2)
        self._macd_hist: deque[float] = deque(maxlen=512)
        self._d_hist: deque[float] = deque(maxlen=512)
        self.value: float | None = None
        self._prev: float | None = None

    def update(self, src: float) -> float | None:
        f = self._fast.update(src)
        s = self._slow.update(src)
        if f is None or s is None:
            return None
        macd = f - s
        self._macd_hist.append(macd)
        k = stoch_series(self._macd_hist, self._cycle)
        if k is None:
            return None
        d = self._d1.update(k)
        if d is None:
            return None
        self._d_hist.append(d)
        kd = stoch_series(self._d_hist, self._cycle)
        if kd is None:
            return None
        stc = self._d2.update(kd)
        if stc is None:
            return None
        stc = max(0.0, min(100.0, stc))
        self._prev = self.value
        self.value = stc
        return stc

    def crossed_over(self, level: float) -> bool:
        if self._prev is None or self.value is None:
            return False
        return self._prev <= level and self.value > level

    def crossed_under(self, level: float) -> bool:
        if self._prev is None or self.value is None:
            return False
        return self._prev >= level and self.value < level
STRATEGY_SLUG = "tv-macd-lo-tuvk5"


class MacdLoTuvk5Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 12
    slow_len: PositiveInt = 26
    sig_len: PositiveInt = 9
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MacdLoTuvk5(Strategy):
    def __init__(self, config: MacdLoTuvk5Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._macd = _MacdDelta(int(config.fast_len), int(config.slow_len), int(config.sig_len))
        self._prev_delta: float | None = None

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
        c = bar.close.as_double()
        _, _, delta = self._macd.update(c)
        if delta is None:
            return
        zero = 0.0
        if self._prev_delta is not None:
            if crossed_over(self._prev_delta, zero, delta, zero) and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
            if crossed_under(self._prev_delta, zero, delta, zero) and self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
        self._prev_delta = delta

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
