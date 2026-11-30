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


class _Atr:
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


class _EmaSeed:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._buf: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._buf.append(x)
            if len(self._buf) < self.length:
                return None
            self.v = sum(self._buf) / self.length
            return self.v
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


class _RsiEmaChange:
    """Pine RSI of EMA(close,len) change (v4 script #476)."""

    def __init__(self, length: int) -> None:
        self._ema = _EmaSeed(length)
        self._up = _Rma(length)
        self._dn = _Rma(length)
        self._prev_ema: float | None = None
        self._sig = _EmaSeed(21)

    def update(self, close: float) -> tuple[float | None, float | None]:
        ema = self._ema.update(close)
        if ema is None or self._prev_ema is None:
            self._prev_ema = ema
            return None, None
        ch = ema - self._prev_ema
        self._prev_ema = ema
        up = self._up.update(max(ch, 0.0))
        dn = self._dn.update(max(-ch, 0.0))
        if up is None or dn is None:
            return None, None
        rsi = 100.0 if dn == 0 else (0.0 if up == 0 else 100.0 - 100.0 / (1.0 + up / dn))
        sig = self._sig.update(rsi)
        return rsi, sig


def cci_tail(typical: deque[float], length: int) -> float | None:
    if len(typical) < length:
        return None
    window = list(typical)[-length:]
    mean = sum(window) / length
    md = sum(abs(x - mean) for x in window) / length
    if md == 0:
        return 0.0
    return (window[-1] - mean) / (0.015 * md)


class _LaguerreCuCd:
    def __init__(self, alpha: float) -> None:
        self.gamma = 1.0 - alpha
        self.l0 = self.l1 = self.l2 = self.l3 = 0.0
        self.cu = self.cd = 0.0
        self._pcu = self._pcd = 0.0

    def update(self, src: float) -> tuple[float, float, bool, bool]:
        g = self.gamma
        l0 = (1 - g) * src + g * self.l0
        l1 = -g * l0 + self.l0 + g * self.l1
        l2 = -g * l1 + self.l1 + g * self.l2
        l3 = -g * l2 + self.l2 + g * self.l3
        cu = (l0 - l1 if l0 > l1 else 0) + (l1 - l2 if l1 > l2 else 0) + (l2 - l3 if l2 > l3 else 0)
        cd = (l1 - l0 if l0 < l1 else 0) + (l2 - l1 if l1 < l2 else 0) + (l3 - l2 if l2 < l3 else 0)
        cross_up = self._pcu <= self._pcd and cu > cd
        cross_dn = self._pcu >= self._pcd and cu < cd
        self.l0, self.l1, self.l2, self.l3 = l0, l1, l2, l3
        self.cu, self.cd = cu, cd
        self._pcu, self._pcd = cu, cd
        return cu, cd, cross_up, cross_dn


class _VwapSession:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def step(self, day: str, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = 0.0
            self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


def macd_triple(
    closes: deque[float],
    fast: int,
    slow: int,
    sig: int,
    ema_f: _EmaSeed,
    ema_s: _EmaSeed,
    ema_sig: _EmaSeed,
) -> tuple[float | None, float | None, float | None]:
    c = closes[-1]
    ef = ema_f.update(c)
    es = ema_s.update(c)
    if ef is None or es is None:
        return None, None, None
    macd = ef - es
    s = ema_sig.update(macd)
    if s is None:
        return macd, None, None
    return macd, s, macd - s

class _SuperTrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._atr = _Atr(atr_len)
        self._factor = factor
        self._upper = self._lower = None
        self._dir = 1
        self.value = None

    def update(self, h: float, l: float, c: float) -> float | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None
        hl2 = (h + l) / 2.0
        up = hl2 + self._factor * atr
        dn = hl2 - self._factor * atr
        if self._upper is None:
            self._upper, self._lower = up, dn
        else:
            self._upper = min(up, self._upper) if c < self._upper else up
            self._lower = max(dn, self._lower) if c > self._lower else dn
        if self._dir == -1 and c > self._upper:
            self._dir = 1
        elif self._dir == 1 and c < self._lower:
            self._dir = -1
        self.value = self._lower if self._dir == 1 else self._upper
        return self.value

STRATEGY_SLUG = "tv-lucky13-7fab1"


class Lucky137fab1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 13
    vol_mult: PositiveFloat = 1.2
    tp_pct: PositiveFloat = 2.0
    sl_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Lucky137fab1(Strategy):
    def __init__(self, config: Lucky137fab1Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _EmaSeed(int(config.ema_len))
        self._vwap = _VwapSession()
        self._vols: deque[float] = deque(maxlen=25)
        self._prev_c = self._prev_ema = None
        self._entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = float(bar.volume) if bar.volume else 0.0
        day = str(bar.ts_event // 86_400_000_000_000)
        vwap = self._vwap.step(day, (h + l + c) / 3.0, vol)
        ema = self._ema.update(c)
        self._vols.append(vol)
        if vwap is None or ema is None or self._prev_c is None or self._prev_ema is None:
            self._prev_c, self._prev_ema = c, ema
            return
        vma = sma_tail(self._vols, 20)
        vol_ok = vma is not None and vol > vma * float(self.config.vol_mult)
        buy = c > o and c > ema and self._prev_c <= self._prev_ema and vol_ok and c > vwap
        sell = c < o and c < ema and self._prev_c >= self._prev_ema and vol_ok and c < vwap
        iid = self.config.instrument_id
        tp = float(self.config.tp_pct) / 100.0
        sl = float(self.config.sl_pct) / 100.0
        if self.portfolio.is_net_long(iid) and self._entry:
            if l <= self._entry * (1.0 - sl) or h >= self._entry * (1.0 + tp):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        if self.portfolio.is_net_short(iid) and self._entry:
            if h >= self._entry * (1.0 + sl) or l <= self._entry * (1.0 - tp):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        if buy and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif sell and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._entry = c
        elif buy and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif sell and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._entry = c
        self._prev_c, self._prev_ema = c, ema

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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
