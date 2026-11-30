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


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float | None:
        if self.value is None:
            self.value = src
            return None
        self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value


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


def wma_tail(values: deque[float], length: int) -> float | None:
    if length <= 0 or len(values) < length:
        return None
    window = list(values)[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def roc_pct(cur: float, prev: float) -> float:
    if prev == 0:
        return 0.0
    return (cur - prev) / prev * 100.0


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def linreg_ab(y: deque[float], x: deque[float], length: int) -> tuple[float, float] | None:
    if len(y) < length or len(x) < length:
        return None
    ys = list(y)[-length:]
    xs = list(x)[-length:]
    xbar = sum(xs) / length
    ybar = sum(ys) / length
    num = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(xs, ys))
    den = sum((xi - xbar) ** 2 for xi in xs)
    if den == 0:
        return ybar, 0.0
    b = num / den
    a = ybar - b * xbar
    return a, b


def macd_triple(series: deque[float], fast: int, slow: int, signal: int) -> tuple[float | None, float | None]:
    if len(series) < slow + signal:
        return None, None
    ema_f: float | None = None
    ema_s: float | None = None
    sig: float | None = None
    macd: float | None = None
    for v in series:
        ema_f = v if ema_f is None else (2 / (fast + 1)) * v + (1 - 2 / (fast + 1)) * ema_f
        ema_s = v if ema_s is None else (2 / (slow + 1)) * v + (1 - 2 / (slow + 1)) * ema_s
        if ema_f is None or ema_s is None:
            continue
        macd = ema_f - ema_s
        sig = macd if sig is None else (2 / (signal + 1)) * macd + (1 - 2 / (signal + 1)) * sig
    return macd, sig


def rising_tail(values: deque[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    xs = list(values)[-n - 1 :]
    return all(xs[i] > xs[i - 1] for i in range(1, len(xs)))


def falling_tail(values: deque[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    xs = list(values)[-n - 1 :]
    return all(xs[i] < xs[i - 1] for i in range(1, len(xs)))


def utc_day_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d")
STRATEGY_SLUG = "tv-x48-adpt-a1520"


class X48AdptA1520Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bars_up: PositiveInt = 3
    bars_down: PositiveInt = 3
    bars_up_stop: PositiveInt = 2
    bars_down_stop: PositiveInt = 2
    ma_fast: PositiveInt = 8
    ma_slow: PositiveInt = 32
    ma_mid: PositiveInt = 50
    ma_long: PositiveInt = 200
    stop_pct: PositiveFloat = 5.0
    tp_long_pct: PositiveFloat = 99999.0
    tp_short_pct: PositiveFloat = 20.0
    auto_stop: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class X48AdptA1520(Strategy):
    def __init__(self, config: X48AdptA1520Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._fast = _PineEma(int(config.ma_fast))
        self._slow = _PineEma(int(config.ma_slow))
        self._mid = _PineEma(int(config.ma_mid))
        self._long = _PineEma(int(config.ma_long))
        self._ups = 0
        self._dns = 0
        self._pfast: float | None = None
        self._pmid: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h, l = bar.high.as_double(), bar.low.as_double()
        self._closes.append(c)
        if len(self._closes) < 3:
            return
        prev = list(self._closes)[-2]
        self._ups = self._ups + 1 if c > prev else 0
        self._dns = self._dns + 1 if c < prev else 0
        fast = self._fast.update(c)
        slow = self._slow.update(c)
        mid = self._mid.update(c)
        golden = self._long.update(c)
        if None in (fast, slow, mid, golden):
            return
        death = mid
        cs = list(self._closes)
        fast_up_death = self._pfast is not None and self._pmid is not None and crossed_under(self._pfast, self._pmid, fast, death)
        fast_dn_death = self._pfast is not None and self._pmid is not None and crossed_over(self._pfast, self._pmid, fast, death)
        if self._entry and self._stop_price and self._take_price:
            if self.portfolio.is_net_long(iid):
                if l <= self._stop_price or h >= self._take_price:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._stop_price = self._take_price = None
            elif self.portfolio.is_net_short(iid):
                if h >= self._stop_price or l <= self._take_price:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._stop_price = self._take_price = None
        if self.config.auto_stop and self.portfolio.is_net_long(iid):
            cond = (
                self._dns >= int(self.config.bars_down_stop)
                and c > golden
                and cs[-3] < death
                and cs[-2] < death
                and c < death
            ) or fast_up_death
            if cond:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
        if self.config.auto_stop and self.portfolio.is_net_short(iid):
            cond = (
                self._ups >= int(self.config.bars_up_stop)
                and c < golden
                and cs[-3] > death
                and cs[-2] > death
                and c > death
            ) or fast_dn_death
            if cond:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
        if self._ups >= int(self.config.bars_up) and c > golden and fast > golden:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
                self._entry = c
                sl = c * float(self.config.stop_pct) / 100.0
                tp = c * float(self.config.tp_long_pct) / 100.0
                self._stop_price = c - sl if sl > 0 else None
                self._take_price = c + tp if tp < c * 100 else None
        if self._dns >= int(self.config.bars_down) and c < golden and fast < golden:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
                self._entry = c
                sl = c * float(self.config.stop_pct) / 100.0
                tp = c * float(self.config.tp_short_pct) / 100.0
                self._stop_price = c + sl if sl > 0 else None
                self._take_price = c - tp if tp > 0 else None
        self._pfast, self._pmid = fast, death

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
