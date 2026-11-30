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


class _DmiLines:
    def __init__(self, dilen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._ph = self._pl = self._pc = None
        self.plus = self.minus = 0.0

    def update(self, h: float, l: float, c: float) -> tuple[float, float] | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        down = self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        tr_r = self._tr.update(tr)
        p_r = self._plus.update(p_dm)
        m_r = self._minus.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (tr_r, p_r, m_r) or tr_r == 0:
            return None
        self.plus = 100.0 * p_r / tr_r
        self.minus = 100.0 * m_r / tr_r
        return self.plus, self.minus


def bollinger(closes: deque[float], length: int, mult: float) -> tuple[float | None, float | None, float | None]:
    if len(closes) < length:
        return None, None, None
    window = list(closes)[-length:]
    basis = sum(window) / length
    var = sum((x - basis) ** 2 for x in window) / length
    dev = mult * math.sqrt(var)
    return basis, basis + dev, basis - dev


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
        gain = max(d, 0.0)
        loss = max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain = gain
            self.avg_loss = loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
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


class _Mfi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._pos: deque[float] = deque(maxlen=n)
        self._neg: deque[float] = deque(maxlen=n)
        self._pt: float | None = None
        self.value: float | None = None

    def update(self, tp: float, vol: float) -> float | None:
        flow = tp * vol
        if self._pt is not None:
            if tp > self._pt:
                self._pos.append(flow)
                self._neg.append(0.0)
            elif tp < self._pt:
                self._pos.append(0.0)
                self._neg.append(flow)
            else:
                self._pos.append(0.0)
                self._neg.append(0.0)
        self._pt = tp
        if len(self._pos) < self.n:
            return None
        ps, ns = sum(self._pos), sum(self._neg)
        if ns == 0:
            self.value = 100.0 if ps > 0 else 50.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + ps / ns)
        return self.value


def wma_tail(values: deque[float], length: int) -> float | None:
    if length <= 0 or len(values) < length:
        return None
    window = list(values)[-length:]
    weights = range(1, length + 1)
    den = length * (length + 1) / 2.0
    return sum(w * x for w, x in zip(weights, window)) / den


def hull_tail(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    w1 = wma_tail(values, half)
    w2 = wma_tail(values, length)
    if w1 is None or w2 is None:
        return None
    raw = deque(list(values)[-max(length, half) :] + [2.0 * w1 - w2])
    sqrt_l = max(1, int(math.sqrt(length)))
    return wma_tail(raw, sqrt_l)


class _Laguerre:
    def __init__(self, gamma: float) -> None:
        self.g = gamma
        self.l0 = self.l1 = self.l2 = self.l3 = 0.0

    def update(self, c: float) -> float | None:
        l0p, l1p, l2p, l3p = self.l0, self.l1, self.l2, self.l3
        self.l0 = (1.0 - self.g) * c + self.g * l0p
        self.l1 = -self.g * self.l0 + l0p + self.g * l1p
        self.l2 = -self.g * self.l1 + l1p + self.g * l2p
        self.l3 = -self.g * self.l2 + l2p + self.g * l3p
        cu = (self.l0 - self.l1 if self.l0 >= self.l1 else 0.0)
        cu += self.l1 - self.l2 if self.l1 >= self.l2 else 0.0
        cu += self.l2 - self.l3 if self.l2 >= self.l3 else 0.0
        cd = (0.0 if self.l0 >= self.l1 else self.l1 - self.l0)
        cd += 0.0 if self.l1 >= self.l2 else self.l2 - self.l1
        cd += 0.0 if self.l2 >= self.l3 else self.l3 - self.l2
        if cu + cd == 0:
            return 0.0
        return cu / (cu + cd)
STRATEGY_SLUG = "tv-alphatrail-6bw7"

class Alphatrail6bw7Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    coeff: PositiveFloat = 1.0
    common_period: PositiveInt = 14
    no_volume: bool = False
    enable_trailing: bool = True
    trail_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Alphatrail6bw7(Strategy):
    def __init__(self, config: Alphatrail6bw7Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _AtrRma(int(config.common_period))
        self._rsi = _RsiWilder(int(config.common_period))
        self._mfi = _Mfi(int(config.common_period))
        self._alphas: deque[float] = deque(maxlen=4)
        self._long_trail: float = 0.0
        self._short_trail: float = 1e12

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        tp = (h + l + c) / 3.0
        atrv = self._atr.update(h, l, c)
        if atrv is None:
            return
        bull: bool
        if self.config.no_volume:
            rv = self._rsi.update(c)
            if rv is None:
                return
            bull = rv >= 50.0
        else:
            mv = self._mfi.update(tp, bar.volume.as_double())
            if mv is None:
                return
            bull = mv >= 50.0
        prev_a = self._alphas[-1] if self._alphas else 0.0
        up_t = l - atrv * float(self.config.coeff)
        dn_t = h + atrv * float(self.config.coeff)
        alpha = max(up_t, prev_a) if bull else min(dn_t, prev_a)
        lag2 = self._alphas[-2] if len(self._alphas) >= 2 else None
        prev_lag2 = self._alphas[-3] if len(self._alphas) >= 3 else None
        buy = lag2 is not None and prev_lag2 is not None and alpha > lag2 and prev_a <= prev_lag2
        sell = lag2 is not None and prev_lag2 is not None and alpha < lag2 and prev_a >= prev_lag2
        trail = float(self.config.trail_pct) * 0.01
        if self.portfolio.is_net_long(iid) and self.config.enable_trailing:
            stop_val = c * (1.0 - trail)
            self._long_trail = max(stop_val, self._long_trail)
            if l <= self._long_trail:
                self.close_all_positions(iid, reduce_only=True)
                self._long_trail = 0.0
        if self.portfolio.is_net_short(iid) and self.config.enable_trailing:
            stop_val = c * (1.0 + trail)
            self._short_trail = min(stop_val, self._short_trail)
            if h >= self._short_trail:
                self.close_all_positions(iid, reduce_only=True)
                self._short_trail = 1e12
        if buy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._long_trail = c * (1.0 - trail)
        if sell:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._short_trail = c * (1.0 + trail)
        self._alphas.append(alpha)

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
