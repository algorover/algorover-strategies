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
from datetime import timedelta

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
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def ema_step(prev: float | None, x: float, n: int) -> float | None:
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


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


def pivot_high(highs: list[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    i = len(highs) - 1 - right
    x = highs[i]
    for j in range(i - left, i + right + 1):
        if j != i and highs[j] >= x:
            return None
    return x


def pivot_low(lows: list[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    i = len(lows) - 1 - right
    x = lows[i]
    for j in range(i - left, i + right + 1):
        if j != i and lows[j] <= x:
            return None
    return x
STRATEGY_SLUG = "tv-atr-exh-5f9ed"

class AtrExh5f9edConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 5
    level_diff_pct: PositiveFloat = 0.005
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 2.0
    vol_len: PositiveInt = 20
    vol_mult: PositiveFloat = 1.5
    rr: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_total_exposure_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0


class AtrExh5f9ed(Strategy):
    def __init__(self, config: AtrExh5f9edConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=400)
        self._lows: deque[float] = deque(maxlen=400)
        self._closes: deque[float] = deque(maxlen=400)
        self._vols: deque[float] = deque(maxlen=400)
        self._opens: deque[float] = deque(maxlen=400)
        self._atr = _Atr(int(config.atr_len))
        self._last_ph = self._last_pl = None
        self._entry = self._sl = self._tp = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c, v = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        self._vols.append(v)
        self._opens.append(o)
        ph = pivot_high(list(self._highs), int(self.config.pivot_left), int(self.config.pivot_right))
        pl = pivot_low(list(self._lows), int(self.config.pivot_left), int(self.config.pivot_right))
        if ph is not None:
            self._last_ph = ph
        if pl is not None:
            self._last_pl = pl
        atr = self._atr.update(h, l, c)
        if self._last_ph is None or self._last_pl is None or atr is None:
            return
        vol_sma = sma_tail(list(self._vols), int(self.config.vol_len)) or v
        is_vol = v > vol_sma * float(self.config.vol_mult)
        ld = float(self.config.level_diff_pct)
        near_pl = l <= self._last_pl * (1 + ld) and l >= self._last_pl * (1 - ld)
        near_ph = h >= self._last_ph * (1 - ld) and h <= self._last_ph * (1 + ld)
        bull = (c > o) or (c > list(self._highs)[-2])
        bear = (c < o) or (c < list(self._lows)[-2])
        long_cond = near_pl and (self._last_ph - l) > atr * float(self.config.atr_mult) and is_vol and bull
        short_cond = near_ph and (c - self._last_pl) > atr * float(self.config.atr_mult) and is_vol and bear
        if self.portfolio.is_net_long(iid) and self._sl and self._tp and (l <= self._sl or h >= self._tp):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._sl = self._tp = None
        elif self.portfolio.is_net_short(iid) and self._sl and self._tp and (h >= self._sl or l <= self._tp):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._sl = self._tp = None
        if long_cond and self.portfolio.is_flat(iid):
            sl = min(self._last_pl, l)
            risk = c - sl
            if risk > 0:
                self._open(c, OrderSide.BUY)
                self._entry = c
                self._sl = sl
                self._tp = c + risk * float(self.config.rr)
        if short_cond and self.portfolio.is_flat(iid):
            sl = max(self._last_ph, h)
            risk = sl - c
            if risk > 0:
                self._open(c, OrderSide.SELL)
                self._entry = c
                self._sl = sl
                self._tp = c - risk * float(self.config.rr)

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
