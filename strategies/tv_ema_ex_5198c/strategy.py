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
from datetime import datetime, timezone


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def prime_number_up_band(price: float, percent: float, previous: float) -> float:
    base = int(round(price))
    if base <= 2:
        return previous
    distance = int(base * percent / 100.0)
    root = int(base**0.5)
    for candidate in range(base, base + distance + 1):
        ok = candidate > 1
        for divisor in range(2, root + 1):
            if candidate % divisor == 0:
                ok = False
                break
        if ok:
            return float(candidate)
    return previous


def prime_number_dn_band(price: float, percent: float, previous: float) -> float:
    base = int(round(price))
    if base <= 2:
        return previous
    distance = int(base * percent / 100.0)
    root = int(base**0.5)
    for candidate in range(base, base - distance - 1, -1):
        ok = candidate > 1
        for divisor in range(2, root + 1):
            if candidate % divisor == 0:
                ok = False
                break
        if ok:
            return float(candidate)
    return previous


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    n = len(y)
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    num = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return y[-1]
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 + offset)


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    wh = wma_tail(values, half)
    wf = wma_tail(values, length)
    if wh is None or wf is None:
        return None
    return wma_tail([2.0 * wh - wf], sqrt_l)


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


class _EmaSeed:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast = _EmaSeed(fast)
        self.slow = _EmaSeed(slow)
        self.sig = _EmaSeed(sig)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        f = self.fast.update(x)
        s = self.slow.update(x)
        if f is None or s is None:
            return None, None
        self.line = f - s
        self.signal = self.sig.update(self.line)
        return self.line, self.signal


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
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain, self.avg_loss = gain, loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value
STRATEGY_SLUG = "tv-ema-ex-5198c"


class EmaEx5198cConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    week_bar_type: BarType = BarType.from_str("BTCUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL")
    ma_type: str = "EMA"
    long_ma: PositiveInt = 200
    short_ma: PositiveInt = 5
    mid_ma: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_sig: PositiveInt = 9
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_total_exposure_fraction: PositiveFloat = 0.08
    max_equivalent_leverage: PositiveFloat = 10.0


class EmaEx5198c(Strategy):
    def __init__(self, config: EmaEx5198cConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._lt = self._st = self._mt = None
        self._prev_st = self._prev_mt = None
        self._week_macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_sig))
        self._w_line = self._w_sig = None
        self._prev_wline = self._prev_wsig = None

    def _ma(self, seed: float | None, x: float, n: int) -> float:
        return ema_step(seed, x, n)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.request_bars(self.config.week_bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)
        self.subscribe_bars(self.config.week_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        iid = self.config.instrument_id
        if bar.bar_type == self.config.week_bar_type:
            c = bar.close.as_double()
            line, sig = self._week_macd.update(c)
            if line is None or sig is None:
                return
            self._prev_wline, self._prev_wsig = self._w_line, self._w_sig
            self._w_line, self._w_sig = line, sig
            if (
                self.portfolio.is_net_long(iid)
                and self._prev_wline is not None
                and self._prev_wsig is not None
                and crossed_under(self._prev_wline, self._prev_wsig, line, sig)
            ):
                self.close_all_positions(iid, reduce_only=True)
            return
        if bar.bar_type != self.config.bar_type:
            return
        c = bar.close.as_double()
        self._closes.append(c)
        n1, n2, n3 = int(self.config.long_ma), int(self.config.short_ma), int(self.config.mid_ma)
        self._lt = self._ma(self._lt, c, n1)
        self._prev_st, self._prev_mt = self._st, self._mt
        self._st = self._ma(self._st, c, n2)
        self._mt = self._ma(self._mt, c, n3)
        if None in (self._lt, self._st, self._mt, self._prev_st, self._prev_mt):
            return
        enter = crossed_over(self._prev_st, self._prev_mt, self._st, self._mt) and c > self._lt
        if enter and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
        if self.portfolio.is_net_long(iid) and crossed_under(self._prev_st, self._prev_mt, self._st, self._mt):
            self.close_all_positions(iid, reduce_only=True)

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
