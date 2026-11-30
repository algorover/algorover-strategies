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

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from math import log10

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return (sum((x - m) ** 2 for x in window) / length) ** 0.5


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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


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


class _SupertrendDual:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._factor = factor
        self._atr = _Atr(atr_len)
        self.trend = 1
        self._up1 = self._dn1 = 0.0
        self._pc: float | None = None
        self.trend_up = 0.0
        self.trend_down = 0.0
        self._trend_prev = 1

    def update(self, h: float, l: float, c: float, c_prev: float) -> tuple[int, int]:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        up = hl2 - self._factor * (atr or 0.0)
        dn = hl2 + self._factor * (atr or 0.0)
        if atr is None:
            self._pc = c
            return self.trend, self._trend_prev
        if c_prev > self.trend_up:
            up = max(up, self.trend_up)
        if c_prev < self.trend_down:
            dn = min(dn, self.trend_down)
        self.trend_up, self.trend_down = up, dn
        prev = self.trend
        if c > self.trend_down:
            self.trend = 1
        elif c < self.trend_up:
            self.trend = -1
        self._pc = c
        trend_prev = prev
        self._trend_prev = self.trend
        return self.trend, trend_prev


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


def fisher_series(highs: list[float], lows: list[float], closes: list[float], length: int) -> tuple[float, float] | None:
    if len(closes) < length:
        return None
    hh = max(highs[-length:])
    ll = min(lows[-length:])
    if hh == ll:
        return None
    raw = 0.33 * 2 * ((closes[-1] - ll) / (hh - ll) - 0.5)
    return raw, closes[-1]


def chop_index(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    atr_sum = 0.0
    for i in range(-n, 0):
        h, l = highs[i], lows[i]
        cp = closes[i - 1]
        atr_sum += max(h - l, abs(h - cp), abs(l - cp))
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 100.0
    return 100 * log10(atr_sum / (hh - ll)) / log10(n)


class _SupertrendNautilus:
    # Pine ta.supertrend direction: dir 1 bearish band above, -1 bullish band below.

    def __init__(self, mult: float, period: int) -> None:
        self._core = _Atr(period)
        self.mult = mult
        self.dir = 1
        self._up = self._dn = 0.0
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, int]:
        atr = self._core.update(h, l, c)
        prev = self.dir
        hl2 = (h + l) / 2.0
        if atr is None:
            self._pc = c
            return self.dir, prev
        up = hl2 - self.mult * atr
        dn = hl2 + self.mult * atr
        up = max(up, self._up) if self._pc > self._up else up
        dn = min(dn, self._dn) if self._pc < self._dn else dn
        self._up, self._dn = up, dn
        if c > self._dn:
            self.dir = -1
        elif c < self._up:
            self.dir = 1
        self._pc = c
        return self.dir, prev


def pivot_high_confirmed(highs: list[float], left: int) -> float | None:
    if len(highs) < 2 * left + 1:
        return None
    mid = -left - 1
    v = highs[mid]
    for i in range(1, left + 1):
        if highs[mid - i] >= v or highs[mid + i] >= v:
            return None
    return v


def pivot_low_confirmed(lows: list[float], left: int) -> float | None:
    if len(lows) < 2 * left + 1:
        return None
    mid = -left - 1
    v = lows[mid]
    for i in range(1, left + 1):
        if lows[mid - i] <= v or lows[mid + i] <= v:
            return None
    return v


def ema_step(prev: float | None, x: float, n: int) -> float:
    a = 2.0 / (n + 1.0)
    return x if prev is None else a * x + (1.0 - a) * prev


class _HaState:
    def __init__(self) -> None:
        self._o: float | None = None
        self._c: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        if self._o is None:
            ha_c = (o + h + l + c) / 4.0
            ha_o = (o + c) / 2.0
        else:
            ha_c = (o + h + l + c) / 4.0
            ha_o = (self._o + self._c) / 2.0
        ha_h = max(h, ha_o, ha_c)
        ha_l = min(l, ha_o, ha_c)
        self._o, self._c = ha_o, ha_c
        return ha_o, ha_h, ha_l, ha_c

STRATEGY_SLUG = "tv-piv-scl-975fd"


class PivScl975fdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 200
    pivot_len: PositiveInt = 8
    adx_len: PositiveInt = 14
    adx_min: PositiveFloat = 25.0
    atr_len: PositiveInt = 14
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_total_exposure_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0


class PivScl975fd(Strategy):
    def __init__(self, config: PivScl975fdConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema_len))
        self._atr = _Atr(int(config.atr_len))
        self._adx_r = _Rma(int(config.adx_len))
        self._pdm = _Rma(int(config.adx_len))
        self._mdm = _Rma(int(config.adx_len))
        self._pc_h = self._pc_l = None
        self._hs: deque[float] = deque(maxlen=32)
        self._ls: deque[float] = deque(maxlen=32)
        self._long_adds = 0
        self._short_adds = 0
        self._avg_entry: float | None = None
        self._limit_tp: float | None = None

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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        ema = self._ema.update(c)
        atr = self._atr.update(h, l, c)
        if self._pc_h is not None:
            up = max(h - self._pc_h, 0.0)
            dn = max(self._pc_l - l, 0.0) if self._pc_l is not None else 0.0
            pdm = self._pdm.update(up)
            mdm = self._mdm.update(dn)
            if pdm and mdm and (pdm + mdm) > 0:
                adx = self._adx_r.update(abs(pdm - mdm) / (pdm + mdm) * 100.0)
            else:
                adx = None
        else:
            adx = None
        self._pc_h, self._pc_l = h, l
        self._hs.append(h)
        self._ls.append(l)
        if ema is None or adx is None or atr is None:
            return
        pl = pivot_low_confirmed(list(self._ls), int(self.config.pivot_len))
        ph = pivot_high_confirmed(list(self._hs), int(self.config.pivot_len))
        bull = c > ema and adx > float(self.config.adx_min)
        bear = c < ema and adx > float(self.config.adx_min)
        buy = bull and pl is not None
        sell = bear and ph is not None
        flat = self.portfolio.is_flat(iid)
        if flat:
            self._long_adds = self._short_adds = 0
            self._avg_entry = None
            self._limit_tp = None
        open_trades = 1 if not flat else 0
        tp_mult = 3.0 if open_trades <= 1 else 2.0 if open_trades == 2 else 1.5 if open_trades == 3 else 1.2
        if self.portfolio.is_net_long(iid) and self._avg_entry is not None:
            self._limit_tp = self._avg_entry + atr * tp_mult
            if h >= (self._limit_tp or h):
                self.close_all_positions(iid, reduce_only=True)
                self._avg_entry = None
        if self.portfolio.is_net_short(iid) and self._avg_entry is not None:
            self._limit_tp = self._avg_entry - atr * tp_mult
            if l <= (self._limit_tp or l):
                self.close_all_positions(iid, reduce_only=True)
                self._avg_entry = None
        frac_steps = [0.1, 0.1, 0.2, 0.4, 0.8]
        if buy and self._long_adds < 5 and (flat or (self._avg_entry and c < self._avg_entry)):
            self._open(c, OrderSide.BUY)
            self._long_adds += 1
            self._avg_entry = c if self._avg_entry is None else (self._avg_entry + c) / 2.0
        if sell and self._short_adds < 5 and (flat or (self._avg_entry and c > self._avg_entry)):
            self._open(c, OrderSide.SELL)
            self._short_adds += 1
            self._avg_entry = c if self._avg_entry is None else (self._avg_entry + c) / 2.0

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
