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

from datetime import datetime, timezone


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.length:
                return None
            self.v = sum(self._seed) / self.length
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _SmaBuf:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        return sum(self._buf) / len(self._buf)


class _Stdev:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        w = list(self._buf)
        m = sum(w) / len(w)
        return sqrt(sum((v - m) ** 2 for v in w) / len(w))


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self.prev: float | None = None
        self.ag: float | None = None
        self.al: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        g, l = max(d, 0.0), max(-d, 0.0)
        if self.ag is None:
            self.ag, self.al = g, l
            return None
        self.ag = (self.ag * (self.length - 1) + g) / self.length
        self.al = (self.al * (self.length - 1) + l) / self.length
        if self.al == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self.ag / self.al)


class _StochK:
    def __init__(self, length: int) -> None:
        self.length = length
        self._hs: deque[float] = deque(maxlen=length)
        self._ls: deque[float] = deque(maxlen=length)
        self._cs: deque[float] = deque(maxlen=length)

    def update(self, h: float, l: float, c: float) -> float | None:
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        if len(self._cs) < self.length:
            return None
        hh, ll = max(self._hs), min(self._ls)
        if hh == ll:
            return 50.0
        return 100.0 * (c - ll) / (hh - ll)


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast = _Ema(fast)
        self.slow = _Ema(slow)
        self.sig = _Ema(sig)

    def update(self, c: float) -> tuple[float, float, float] | None:
        f = self.fast.update(c)
        s = self.slow.update(c)
        if f is None or s is None:
            return None
        macd = f - s
        sig = self.sig.update(macd)
        if sig is None:
            return None
        return macd, sig, macd - sig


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


class _Psar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start = start
        self.inc = inc
        self.maximum = maximum
        self.value: float | None = None
        self.prev: float | None = None
        self._uptrend = True
        self._af = start
        self._ep = 0.0
        self._bars = 0
        self._ph: float | None = None
        self._pl: float | None = None

    def update(self, h: float, l: float) -> float | None:
        self._bars += 1
        if self._bars == 1:
            self._uptrend = True
            self._ep = h
            self.value = l
            self._af = self.start
            self.prev = self.value
            self._ph, self._pl = h, l
            return self.value
        if self.value is None:
            return None
        sar = self.value
        if self._uptrend:
            sar = sar + self._af * (self._ep - sar)
            if l < sar:
                self._uptrend = False
                sar = self._ep
                self._ep = l
                self._af = self.start
            else:
                if h > self._ep:
                    self._ep = h
                    self._af = min(self._af + self.inc, self.maximum)
        else:
            sar = sar + self._af * (self._ep - sar)
            if h > sar:
                self._uptrend = True
                sar = self._ep
                self._ep = h
                self._af = self.start
            else:
                if l < self._ep:
                    self._ep = l
                    self._af = min(self._af + self.inc, self.maximum)
        prev = self.value
        self.prev = prev
        self._ph, self._pl = h, l
        self.value = sar
        return sar


class _Obv:
    def __init__(self) -> None:
        self.v = 0.0
        self._pc: float | None = None

    def update(self, c: float, vol: float) -> float:
        if self._pc is None:
            self._pc = c
            return self.v
        if c > self._pc:
            self.v += vol
        elif c < self._pc:
            self.v -= vol
        self._pc = c
        return self.v


def _in_ts_window(ts_ns: int, start_ms: int, end_ms: int) -> bool:
    ms = ts_ns // 1_000_000
    return start_ms <= ms <= end_ms
STRATEGY_SLUG = "tv-ema-sr-142bf"


class EmaSr142bfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 20
    target_pct: PositiveFloat = 0.12
    stop_pct: PositiveFloat = 0.06
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class EmaSr142bf(Strategy):
    def __init__(self, config: EmaSr142bfConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema9 = _Ema(int(config.ema_fast))
        self._ema20 = _Ema(int(config.ema_slow))
        self._e9_prev: float | None = None
        self._e20_prev: float | None = None
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None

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
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        e9, e20 = self._ema9.update(c), self._ema20.update(c)
        if e9 is None or e20 is None or self._e9_prev is None or self._e20_prev is None:
            self._e9_prev, self._e20_prev = e9, e20
            return
        rng = h - l
        strong = rng > 0 and abs(c - o) / rng >= 0.3
        iid = self.config.instrument_id
        if self._entry is not None:
            if self.portfolio.is_net_long(iid):
                if l <= self._stop_price or (self._take_price is not None and h >= self._take_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._stop_price = self._take_price = None
            elif self.portfolio.is_net_short(iid):
                if h >= self._stop_price or (self._take_price is not None and l <= self._take_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._stop_price = self._take_price = None
        buy = crossed_over(self._e9_prev, self._e20_prev, e9, e20) and c > e9 and strong
        sell = crossed_under(self._e9_prev, self._e20_prev, e9, e20) and c < e9 and strong
        if buy and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            self._stop_price = c * (1.0 - float(self.config.stop_pct))
            self._take_price = c * (1.0 + float(self.config.target_pct))
            self._open(c, OrderSide.BUY)
        if sell and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            self._stop_price = c * (1.0 + float(self.config.stop_pct))
            self._take_price = c * (1.0 - float(self.config.target_pct))
            self._open(c, OrderSide.SELL)
        self._e9_prev, self._e20_prev = e9, e20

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
