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


def bollinger_basis_dev(closes: deque[float], length: int, mult: float) -> tuple[float | None, float | None, float | None, float | None]:
    if len(closes) < length:
        return None, None, None, None
    window = list(closes)[-length:]
    basis = sum(window) / length
    var = sum((x - basis) ** 2 for x in window) / length
    dev = mult * math.sqrt(var)
    return basis, basis + dev, basis - dev, dev


class _AtrWilder:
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


class _ClassicSuperTrend:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def line(self) -> float | None:
        if self.up is None or self.down is None:
            return None
        return self.up if self.trend == 1 else self.down

    def update(self, h: float, l: float, c: float, atr: float) -> None:
        raw_up = (h + l) / 2.0 - self.multiplier * atr
        raw_down = (h + l) / 2.0 + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self.up, self.down, self.trend
            prev_close = c if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and c > prior_down:
            self.trend = 1
        elif prior_trend == 1 and c < prior_up:
            self.trend = -1
        self.prev_close = c


def wma_list(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def hma_value(closes: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_p = max(1, round(sqrt(length)))
    raw: list[float] = []
    for end in range(length, len(closes) + 1):
        seg = closes[:end]
        wh = wma_list(seg, half)
        wf = wma_list(seg, length)
        if wh is None or wf is None:
            continue
        raw.append(2 * wh - wf)
    if len(raw) < sqrt_p:
        return None
    return wma_list(raw, sqrt_p)


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n or len(highs) < n or len(lows) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


class _VwapDay:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, day: str, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = 0.0
            self._vol = 0.0
        self.prev = self.value
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


class _HaState:
    def __init__(self) -> None:
        self.ha_open: float | None = None
        self.ha_close: float | None = None

    def step(self, o: float, h: float, l: float, c: float) -> tuple[float, float]:
        ha_c = (o + h + l + c) / 4.0
        if self.ha_open is None:
            ha_o = (o + c) / 2.0
        else:
            ha_o = (self.ha_open + self.ha_close) / 2.0
        self.ha_open, self.ha_close = ha_o, ha_c
        return ha_o, ha_c
STRATEGY_SLUG = "tv-gauss-2862"


class Gauss2862Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gauss_len: PositiveInt = 20
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Gauss2862(Strategy):
    def __init__(self, config: Gauss2862Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ha = _HaState()
        p = int(config.gauss_len)
        w = 2 * math.pi / p
        beta = (1 - math.cos(w)) / (pow(1.414, 2.0 / 3) - 1)
        self._alfa = -beta + math.sqrt(beta * beta + 2 * beta)
        self._ret: deque[float] = deque(maxlen=8)
        self._ret2: deque[float] = deque(maxlen=8)
        self._ret3: deque[float] = deque(maxlen=8)
        self._ret4: deque[float] = deque(maxlen=8)
        self._closezero: float | None = None
        self._dirup = False
        self._long_cond = False
        self._short_cond = False

    def _nz(self, dq: deque[float], lag: int) -> float:
        if len(dq) <= lag:
            return 0.0
        return list(dq)[-(lag + 1)]

    def _filt(self, price: float, dq: deque[float]) -> float:
        a = self._alfa
        oa = 1.0 - a
        return (
            pow(a, 4) * price
            + 4 * oa * self._nz(dq, 0)
            - 6 * pow(oa, 2) * self._nz(dq, 1)
            + 4 * pow(oa, 3) * self._nz(dq, 2)
            - pow(oa, 4) * self._nz(dq, 3)
        )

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
        ha_o, _ = self._ha.step(o, h, l, c)
        ret = self._filt(ha_o, self._ret)
        self._ret.append(ret)
        ret2 = self._filt(ret, self._ret2)
        self._ret2.append(ret2)
        ret3 = self._filt(ret2, self._ret3)
        self._ret3.append(ret3)
        ret4 = 3 * ret - 3 * ret2 + ret3
        self._ret4.append(ret4)
        if len(self._ret4) < 4:
            return
        r = list(self._ret4)
        diff24 = r[-2] - r[-3] - (r[-3] - r[-4])
        long_c = diff24 > 0
        short_c = diff24 < 0
        if long_c and short_c:
            long_c, short_c = self._long_cond, self._short_cond
        if not long_c and not short_c:
            long_c, short_c = self._long_cond, self._short_cond
        self._long_cond, self._short_cond = long_c, short_c
        if self._closezero is None:
            self._closezero = c
        iid = self.config.instrument_id
        if long_c and not short_c and not self._dirup and c > self._closezero:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
            self._closezero = c
            self._dirup = True
        elif long_c and not short_c:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
            self._closezero = c
            self._dirup = True
        elif not long_c and short_c and self._dirup and c < self._closezero:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.SELL)
            self._closezero = c
            self._dirup = False
        elif not long_c and short_c:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.SELL)
            self._closezero = c
            self._dirup = False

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
