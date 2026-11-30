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
STRATEGY_SLUG = "tv-cmb-rmi-2780a"


class CmbRmi2780aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rev_length: PositiveInt = 14
    k_smooth: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    rmi_length: PositiveInt = 20
    buy_zone: PositiveFloat = 40.0
    sell_zone: PositiveFloat = 70.0
    reverse: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class CmbRmi2780a(Strategy):
    def __init__(self, config: CmbRmi2780aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._highs: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=512)
        self._rev_pos = 0.0
        self._rmi_pos = 0.0
        self._xmu: float = 1.0
        self._xmd: float = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _rmi(self, c: float) -> float | None:
        ln = int(self.config.rmi_length)
        if len(self._closes) < ln + 1:
            return None
        xp = list(self._closes)[-ln - 1]
        mom = c - xp
        if mom >= 0:
            self._xmu = self._xmu - (self._xmu / ln) + mom
        else:
            self._xmd = self._xmd - (self._xmd / ln) + abs(mom)
        if self._xmd == 0:
            nres = 100.0
        else:
            rm = self._xmu / self._xmd
            nres = 100.0 * (rm / (1.0 + rm))
        bz = float(self.config.buy_zone)
        sz = float(self.config.sell_zone)
        if nres < bz:
            self._rmi_pos = 1.0
        elif nres > sz:
            self._rmi_pos = -1.0
        return nres

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h, l = bar.high.as_double(), bar.low.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        if len(self._closes) < 4:
            return
        cs = list(self._closes)
        ln = int(self.config.rev_length)
        k = stoch_k(list(self._highs), list(self._lows), cs, ln)
        if k is None:
            return
        ks = int(self.config.k_smooth)
        vf = k
        if ks > 1:
            vf = sma_tail(deque(cs[-ks:], maxlen=ks), ks) or k
        vd = sma_tail(deque([vf] * int(self.config.d_length), maxlen=int(self.config.d_length)), int(self.config.d_length)) or vf
        lv = float(self.config.level)
        if cs[-3] < cs[-2] and c > cs[-2] and vf < vd and vf > lv:
            self._rev_pos = 1.0
        elif cs[-3] > cs[-2] and c < cs[-2] and vf > vd and vf < lv:
            self._rev_pos = -1.0
        self._rmi(c)
        if self._rev_pos == 1.0 and self._rmi_pos == 1.0:
            pos = 1
        elif self._rev_pos == -1.0 and self._rmi_pos == -1.0:
            pos = -1
        else:
            pos = 0
        possig = pos
        if self.config.reverse:
            if possig == 1:
                possig = -1
            elif possig == -1:
                possig = 1
        if possig == 1:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif possig == -1:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        else:
            if self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid):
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
