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


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def highest_tail(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    return max(values[-n:])


def lowest_tail(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    return min(values[-n:])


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


class _AtrRma:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def stdev_tail(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    w = values[-n:]
    m = sum(w) / n
    return math.sqrt(sum((x - m) ** 2 for x in w) / n)


def bb_bands(c: float, closes: list[float], length: int, mult: float) -> tuple[float | None, float | None, float | None]:
    mid = sma_tail(closes, length)
    sd = stdev_tail(closes, length)
    if mid is None or sd is None:
        return None, None, None
    return mid, mid + mult * sd, mid - mult * sd


def kc_bands(h: float, l: float, c: float, closes: list[float], atr: _AtrRma, length: int, mult: float) -> tuple[float | None, float | None, float | None]:
    ema = _Ema(length)
    for x in closes[-length:]:
        ema.update(x)
    mid = ema.v
    a = atr.update(h, l, c)
    if mid is None or a is None:
        return None, None, None
    return mid, mid + mult * a, mid - mult * a


def stoch_k(highs: list[float], lows: list[float], c: float, n: int) -> float | None:
    if len(highs) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (c - ll) / (hh - ll)


def cci_value(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    tp = [(h + l + c) / 3.0 for h, l, c in zip(highs[-n:], lows[-n:], closes[-n:])]
    m = sum(tp) / n
    md = sum(abs(x - m) for x in tp) / n
    if md == 0:
        return 0.0
    return (tp[-1] - m) / (0.015 * md)


def williams_r(c: float, highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return -50.0
    return -100.0 * (hh - c) / (hh - ll)


def normalize_momentum(closes: list[float], lookback: int) -> float | None:
    if len(closes) < lookback + 1:
        return None
    cur, past = closes[-1], closes[-1 - lookback]
    if past == 0:
        return None
    mom = (cur - past) / past
    window = []
    for i in range(lookback, len(closes)):
        p = closes[i - lookback]
        if p != 0:
            window.append((closes[i] - p) / p)
    if len(window) < lookback:
        return None
    lo, hi = min(window[-100:]), max(window[-100:])
    if hi == lo:
        return 0.5
    return (mom - lo) / (hi - lo)
STRATEGY_SLUG = "tv-rbow-9c3ca"


class Rbow9c3caConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_filter: bool = True
    w1: PositiveFloat = 0.33
    w2: PositiveFloat = 0.33
    w3: PositiveFloat = 0.33
    fast_len: PositiveInt = 16
    slow_len: PositiveInt = 22
    take_pct: PositiveFloat = 0.05
    stop_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Rbow9c3ca(Strategy):
    def __init__(self, config: Rbow9c3caConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._closes: deque[float] = deque(maxlen=256)
        self._rsi_f = _RsiWilder(int(config.fast_len))
        self._rsi_s = _RsiWilder(int(config.slow_len))
        self._prev_fast = self._prev_slow = None
        self._entry: float | None = None

    def _magic(self, c: float, h: float, l: float, rsi: _RsiWilder, n: int) -> float | None:
        rv = rsi.update(c)
        cl, hl, ll = list(self._closes), list(self._highs), list(self._lows)
        if rv is None or len(cl) < n:
            return None
        cci = cci_value(hl, ll, cl, n)
        st = stoch_k(hl, ll, c, n)
        if cci is None or st is None:
            return None
        return float(self.config.w2) * cci + float(self.config.w1) * (rv - 50.0) + float(self.config.w3) * (st - 50.0)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        fast = self._magic(c, h, l, self._rsi_f, int(self.config.fast_len))
        slow = self._magic(c, h, l, self._rsi_s, int(self.config.slow_len))
        if fast is None or slow is None:
            return
        up_trend = self._prev_fast is not None and fast > self._prev_fast
        buy = (up_trend or not self.config.trend_filter) and self._prev_slow is not None and self._prev_fast is not None and crossed_under(self._prev_slow, self._prev_fast, slow, fast)
        sell = ((not up_trend) or not self.config.trend_filter) and self._prev_slow is not None and self._prev_fast is not None and crossed_over(self._prev_slow, self._prev_fast, slow, fast)
        if sell and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None
        if buy and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None
        if buy and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif sell and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._entry = c
        ep = self._entry
        if ep is not None:
            if self.portfolio.is_net_long(iid):
                if c >= ep * (1.0 + float(self.config.take_pct)) or c <= ep * (1.0 - float(self.config.stop_pct)):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
            elif self.portfolio.is_net_short(iid):
                if c <= ep * (1.0 - float(self.config.take_pct)) or c >= ep * (1.0 + float(self.config.stop_pct)):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
        self._prev_fast, self._prev_slow = fast, slow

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
