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


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return math.sqrt(var)


def linreg_stddev_channel(closes: list[float], length: int, mult1: float, mult2: float) -> tuple[float, float, float, float] | None:
    if len(closes) < length + 1:
        return None
    window = closes[-(length + 1) : -1]
    n = length
    sum_x = n * (n + 1) / 2.0
    sum_y = sum(window)
    sum_xy = sum(i * window[i - 1] for i in range(1, n + 1))
    sum_xx = sum(i * i for i in range(1, n + 1))
    denom = n * sum_xx - sum_x * sum_x
    if denom == 0:
        return None
    m = (n * sum_xy - sum_x * sum_y) / denom
    b = sum_y / n - m * sum_x / n
    diff = 0.0
    for i in range(1, n + 1):
        y = i * m + b
        diff += (window[i - 1] - y) ** 2
    std = math.sqrt(diff / n)
    upper = b + mult1 * std
    lower = b - mult2 * std
    middle = b
    return upper, lower, middle, std


def ema_tail(closes: list[float], length: int) -> float | None:
    e = None
    for c in closes:
        e = ema_step(e, c, length)
    return e


def dema_tail(closes: list[float], length: int) -> float | None:
    if len(closes) < length + 2:
        return None
    e1 = e2 = None
    for c in closes:
        e1 = ema_step(e1, c, length)
        if e1 is not None:
            e2 = ema_step(e2, e1, length)
    if e1 is None or e2 is None:
        return None
    return 2.0 * e1 - e2


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def hma_tail(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    wh = wma_tail(values, half)
    wf = wma_tail(values, length)
    if wh is None or wf is None:
        return None
    return wma_tail([2.0 * wh - wf], sqrt_l)


class _SmaSeed:
    def __init__(self, n: int) -> None:
        self.n = n
        self._v: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self._v.append(x)
        if len(self._v) < self.n:
            return None
        return sum(self._v) / self.n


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


class _Donchian:
    def __init__(self, n: int) -> None:
        self._h: deque[float] = deque(maxlen=n)
        self._l: deque[float] = deque(maxlen=n)

    def mid(self, h: float, l: float) -> float | None:
        self._h.append(h)
        self._l.append(l)
        if len(self._h) < self._h.maxlen:
            return None
        return (min(self._l) + max(self._h)) / 2.0


class _KaSupertrend:
    def __init__(self, period: int, mult: float) -> None:
        self._atr = _Rma(period)
        self._pc: float | None = None
        self.up = self.dn = None
        self.trend = 1
        self.mult = mult

    def update(self, h: float, l: float, c: float, src: float) -> tuple[int, float | None, float | None]:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        atr = self._atr.update(tr)
        self._pc = c
        prev_trend = self.trend
        if atr is None:
            return prev_trend, self.up, self.dn
        up = src - self.mult * atr
        dn = src + self.mult * atr
        up1 = self.up if self.up is not None else up
        dn1 = self.dn if self.dn is not None else dn
        if c > up1:
            up = max(up, up1)
        if c < dn1:
            dn = min(dn, dn1)
        if prev_trend == -1 and c > dn1:
            self.trend = 1
        elif prev_trend == 1 and c < up1:
            self.trend = -1
        self.up, self.dn = up, dn
        st_line = up if self.trend == 1 else dn
        return prev_trend, st_line, dn if self.trend == 1 else up


def buy_sell_volume(h: float, l: float, c: float, vol: float) -> tuple[float, float]:
    if h == l:
        return 0.0, 0.0
    bv = vol * (c - l) / (h - l)
    sv = vol * (h - c) / (h - l)
    return bv, sv
STRATEGY_SLUG = "tv-dudu-tp-86b49a"


class DuduTp86b49aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma: PositiveInt = 21
    slow_ma: PositiveInt = 49
    sl_atr_len: PositiveInt = 14
    sl_atr_mult: PositiveFloat = 3.0
    rr_ratio: PositiveFloat = 1.8
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class DuduTp86b49a(Strategy):
    def __init__(self, config: DuduTp86b49aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _SmaSeed(int(config.fast_ma))
        self._slow = _SmaSeed(int(config.slow_ma))
        self._atr = _Rma(int(config.sl_atr_len))
        self._pf = self._ps = None
        self._pc: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        atr = self._atr.update(tr)
        self._pc = c
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None or self._pf is None or self._ps is None:
            self._pf, self._ps = f, s
            return
        open_long = crossed_over(self._pf, self._ps, f, s)
        open_short = crossed_under(self._pf, self._ps, f, s)
        close_long = crossed_under(self._pf, self._ps, f, s)
        close_short = crossed_over(self._pf, self._ps, f, s)
        if self.portfolio.is_net_long(iid) and self._stop_price and l <= self._stop_price:
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take_price = None
        elif self.portfolio.is_net_long(iid) and self._take_price and h >= self._take_price:
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take_price = None
        elif self.portfolio.is_net_short(iid) and self._stop_price and h >= self._stop_price:
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take_price = None
        elif self.portfolio.is_net_short(iid) and self._take_price and l <= self._take_price:
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take_price = None
        if close_long and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take_price = None
        if close_short and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take_price = None
        if open_long and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and atr is not None:
            self._stop_price = c - float(self.config.sl_atr_mult) * atr
            self._take_price = c + float(self.config.rr_ratio) * abs(c - self._stop_price)
            self._open(c, OrderSide.BUY)
        elif open_short and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and atr is not None:
            self._stop_price = c + float(self.config.sl_atr_mult) * atr
            self._take_price = c - float(self.config.rr_ratio) * abs(self._stop_price - c)
            self._open(c, OrderSide.SELL)
        self._pf, self._ps = f, s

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
