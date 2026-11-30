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
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ny_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def ny_day_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.strftime("%Y-%m-%d")


def london_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Europe/London"))
    return dt.hour * 60 + dt.minute


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Sma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.n:
            return None
        return sum(self.buf) / self.n


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._atr: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        tr = max(h - l, abs(h - self._prev), abs(l - self._prev))
        self._prev = c
        if self._atr is None:
            self._atr = tr
            return None
        a = 2.0 / (self.n + 1.0)
        self._atr = a * tr + (1.0 - a) * self._atr
        return self._atr


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._avg_g = self._avg_l = 0.0
        self._warm = 0
        self.v: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if self._warm < self.n:
            self._avg_g += g
            self._avg_l += l
            self._warm += 1
            if self._warm < self.n:
                return None
            self._avg_g /= self.n
            self._avg_l /= self.n
        else:
            self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
            self._avg_l = (self._avg_l * (self.n - 1) + l) / self.n
        if self._avg_l == 0:
            self.v = 100.0
        else:
            rs = self._avg_g / self._avg_l
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def pivot_high(highs: list[float], left: int, right: int) -> float | None:
    i = len(highs) - right - 1
    if i < left or i < 0:
        return None
    window = highs[i - left : i + right + 1]
    mid = highs[i]
    if mid != max(window):
        return None
    return mid


def pivot_low(lows: list[float], left: int, right: int) -> float | None:
    i = len(lows) - right - 1
    if i < left or i < 0:
        return None
    window = lows[i - left : i + right + 1]
    mid = lows[i]
    if mid != min(window):
        return None
    return mid


class _Cisd:
    def __init__(self) -> None:
        self.bull_t: float | None = None
        self.bear_t: float | None = None
        self.state = "Neutral"
        self._prev_h: float | None = None
        self._prev_l: float | None = None
        self._prev_c: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> str:
        if self._prev_h is not None and self.bull_t is not None and crossed_over(
            self._prev_c or c, self.bull_t, c, self.bull_t
        ):
            self.state = "Bullish"
        if self._prev_c is not None and self.bear_t is not None and crossed_under(
            self._prev_c, self.bear_t, c, self.bear_t
        ):
            self.state = "Bearish"
        is_inside = (
            self._prev_h is not None
            and self._prev_l is not None
            and h < self._prev_h
            and l > self._prev_l
        )
        if c < o and not is_inside:
            self.bull_t = o
        if c > o and not is_inside:
            self.bear_t = o
        self._prev_h, self._prev_l, self._prev_c = h, l, c
        return self.state
STRATEGY_SLUG = "tv-sec-rot-8ee07f"


class SecRot8ee07fConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 20
    slow_len: PositiveInt = 50
    rs_len: PositiveInt = 20
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 1.5
    rr: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_total_exposure_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0


class SecRot8ee07f(Strategy):
    def __init__(self, config: SecRot8ee07fConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _Ema(int(config.fast_len))
        self._slow = _Ema(int(config.slow_len))
        self._rs = _Ema(int(config.rs_len))
        self._atr = _Atr(int(config.atr_len))
        self._bench = _Sma(int(config.slow_len))
        self._entry = self._sl_price = self._tp_price = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        fast = self._fast.update(c)
        slow = self._slow.update(c)
        bench = self._bench.update(c)
        atr = self._atr.update(h, l, c)
        if None in (fast, slow, bench, atr):
            return
        rel = c / max(bench, 1e-12)
        rel_ma = self._rs.update(rel)
        if rel_ma is None:
            return
        bull = fast > slow and rel > rel_ma
        bear = fast < slow and rel < rel_ma
        mult = float(self.config.atr_mult)
        rr = float(self.config.rr)
        if self.portfolio.is_net_long(iid) and self._entry and self._sl_price and self._tp_price:
            if l <= self._sl_price or h >= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._sl_price = self._tp_price = None
        elif self.portfolio.is_net_short(iid) and self._entry and self._sl_price and self._tp_price:
            if h >= self._sl_price or l <= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._sl_price = self._tp_price = None
        if bull and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._entry = c
                self._sl_price = c - atr * mult
                self._tp_price = c + atr * mult * rr
        elif bear and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._entry = c
                self._sl_price = c + atr * mult
                self._tp_price = c - atr * mult * rr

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
