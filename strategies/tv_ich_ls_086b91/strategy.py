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
STRATEGY_SLUG = "tv-ich-ls-086b91"


class IchLs086b91Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    span2_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    risk_reward: PositiveFloat = 2.0
    exit_atr_len: PositiveInt = 14
    exit_atr_mult: PositiveFloat = 2.0
    close_lag_below: bool = True
    close_lag_above: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class IchLs086b91(Strategy):
    def __init__(self, config: IchLs086b91Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._conv = _Donchian(int(config.conversion_periods))
        self._base = _Donchian(int(config.base_periods))
        self._span2 = _Donchian(int(config.span2_periods))
        d = int(config.displacement)
        self._lead1: deque[float] = deque(maxlen=d * 2 + 4)
        self._lead2: deque[float] = deque(maxlen=d * 2 + 4)
        self._closes: deque[float] = deque(maxlen=d * 3 + 4)
        self._latched_long = False
        self._latched_short = False
        self._stop_price: float | None = None
        self._take_price: float | None = None
        self._ph = self._pl = None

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
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        conv = self._conv.mid(h, l)
        base = self._base.mid(h, l)
        span2 = self._span2.mid(h, l)
        if conv is None or base is None or span2 is None:
            self._ph, self._pl = h, l
            return
        lead1 = (conv + base) / 2.0
        lead2 = span2
        self._lead1.append(lead1)
        self._lead2.append(lead2)
        self._closes.append(c)
        d = int(self.config.displacement)
        if len(self._lead1) < d + 1:
            self._ph, self._pl = h, l
            return
        l1d = self._lead1[-(d + 1)]
        l2d = self._lead2[-(d + 1)]
        lag_ok_long = len(self._closes) >= 2 * d + 2
        l1d2 = self._lead1[-(2 * d + 1)] if lag_ok_long else l1d
        l2d2 = self._lead2[-(2 * d + 1)] if lag_ok_long else l2d
        long_sig = (
            not self._latched_long
            and conv > base
            and lead1 > lead2
            and o > l1d
            and o > l2d
            and c > l1d2
            and c > l2d2
        )
        short_sig = (
            not self._latched_short
            and conv < base
            and lead2 > lead1
            and o < l1d
            and o < l2d
            and c < l1d2
            and c < l2d2
        )
        if self.portfolio.is_net_long(iid) and self._stop_price and l <= self._stop_price:
            self.close_all_positions(iid, reduce_only=True)
            self._latched_long = False
            self._stop_price = self._take_price = None
        elif self.portfolio.is_net_long(iid) and self._take_price and h >= self._take_price:
            self.close_all_positions(iid, reduce_only=True)
            self._latched_long = False
            self._stop_price = self._take_price = None
        elif self.portfolio.is_net_short(iid) and self._stop_price and h >= self._stop_price:
            self.close_all_positions(iid, reduce_only=True)
            self._latched_short = False
            self._stop_price = self._take_price = None
        elif self.portfolio.is_net_short(iid) and self._take_price and l <= self._take_price:
            self.close_all_positions(iid, reduce_only=True)
            self._latched_short = False
            self._stop_price = self._take_price = None
        if self.portfolio.is_net_long(iid) and self.config.close_lag_below and len(self._closes) >= d + 2:
            lag_c = self._closes[-(d + 2)]
            if o < lag_c:
                self.close_all_positions(iid, reduce_only=True)
                self._latched_long = False
        if self.portfolio.is_net_short(iid) and self.config.close_lag_above and len(self._closes) >= d + 2:
            lag_c = self._closes[-(d + 2)]
            if o > lag_c:
                self.close_all_positions(iid, reduce_only=True)
                self._latched_short = False
        if long_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            loss = min(l1d, l2d)
            rr = float(self.config.risk_reward)
            self._stop_price = loss
            self._take_price = o + (o - loss) * rr
            self._latched_long = True
            self._latched_short = False
            self._open(c, OrderSide.BUY)
        elif short_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            loss = max(l1d, l2d)
            rr = float(self.config.risk_reward)
            self._stop_price = loss
            self._take_price = o - (loss - o) * rr
            self._latched_short = True
            self._latched_long = False
            self._open(c, OrderSide.SELL)
        self._ph, self._pl = h, l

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
