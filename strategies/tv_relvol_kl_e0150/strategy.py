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


def wma_tail(values: deque[float], length: int) -> float | None:
    if length <= 0 or len(values) < length:
        return None
    window = list(values)[-length:]
    weights = range(1, length + 1)
    den = length * (length + 1) / 2.0
    return sum(w * j for w, j in zip(window, weights)) / den


def vwma_tail(closes: deque[float], volumes: deque[float], length: int) -> float | None:
    if len(closes) < length or len(volumes) < length:
        return None
    c = list(closes)[-length:]
    v = list(volumes)[-length:]
    denom = sum(v)
    if denom <= 0:
        return None
    return sum(ci * vi for ci, vi in zip(c, v)) / denom


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    return math.sqrt(sum((x - mean) ** 2 for x in window) / length)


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


def _donchian(hs: deque[float], ls: deque[float], n: int) -> float:
    return (max(list(hs)[-n:]) + min(list(ls)[-n:])) / 2.0


def _double_hull(closes: deque[float], offset: int, keh: int) -> tuple[float | None, float | None]:
    if len(closes) < keh + offset + 2:
        return None, None
    seq = list(closes)
    if offset:
        seq = seq[:-offset] if offset < len(seq) else []
    if len(seq) < keh + 2:
        return None, None
    half = max(1, round(keh / 2))
    n2ma = 2.0 * (wma_tail(deque(seq), half) or 0.0) - (wma_tail(deque(seq), keh) or 0.0)
    sqn = max(1, round(math.sqrt(keh)))
    d = deque(seq[-sqn * 2 :])
    d.append(n2ma)
    n1 = wma_tail(d, sqn)
    return n1, n2ma


class _Psar:
    def __init__(self, start: float = 0.02, inc: float = 0.02, mx: float = 0.2) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 1
        self._ready = False

    def update(self, h: float, l: float) -> float | None:
        if not self._ready:
            self.psar = l
            self.ep = h
            self._ready = True
            return self.psar
        prev_psar, prev_trend = self.psar, self.trend
        if prev_trend == 1:
            self.psar = min(prev_psar + self.af * (self.ep - prev_psar), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev_psar - self.af * (self.psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar
STRATEGY_SLUG = "tv-relvol-kl-e0150"


class RelvolKlE0150Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vol_len: PositiveInt = 20
    vol_mult: PositiveFloat = 1.5
    atr_len: PositiveInt = 14
    tsl_atr_len: PositiveInt = 14
    tsl_mult: PositiveFloat = 2.0
    drift_len: PositiveInt = 50
    use_drift: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RelvolKlE0150(Strategy):
    def __init__(self, config: RelvolKlE0150Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._vols: deque[float] = deque(maxlen=256)
        self._atr_vol = _AtrRma(int(config.atr_len))
        self._atr_tsl = _AtrRma(int(config.tsl_atr_len))
        self._atr_hist: deque[float] = deque(maxlen=64)
        self._pct_ch: deque[float] = deque(maxlen=128)
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = bar.volume.as_double()
        self._closes.append(c)
        self._vols.append(v)
        if len(self._closes) < 2:
            return
        atr_v = self._atr_vol.update(h, l, c)
        atr_t = self._atr_tsl.update(h, l, c)
        if atr_v is None or atr_t is None:
            return
        self._atr_hist.append(atr_v)
        avg_atr = sma_tail(self._atr_hist, int(self.config.atr_len))
        std_atr = stdev_tail(self._atr_hist, int(self.config.atr_len))
        if avg_atr is None or std_atr is None:
            return
        rel_vol = (sma_tail(self._vols, int(self.config.vol_len)) or 0.0) * float(self.config.vol_mult)
        s1 = v > rel_vol
        s2 = avg_atr - std_atr < atr_v < avg_atr + std_atr
        ch = math.log(c / list(self._closes)[-2])
        self._pct_ch.append(ch)
        drift = None
        if len(self._pct_ch) >= int(self.config.drift_len):
            mu = sma_tail(self._pct_ch, int(self.config.drift_len)) or 0.0
            sig = stdev_tail(self._pct_ch, int(self.config.drift_len)) or 0.0
            drift = mu - sig * sig * 0.5
        drift_prev = getattr(self, "_drift_prev", None)
        s3 = (drift is not None and drift_prev is not None and drift > drift_prev) or not self.config.use_drift
        self._drift_prev = drift
        tsl_line = l - float(self.config.tsl_mult) * atr_t
        iid = self.config.instrument_id
        flat = (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        if flat:
            self._stop_price = tsl_line
        elif self.portfolio.is_net_long(iid):
            self._stop_price = max(self._stop_price, tsl_line)
        if not flat and l <= self._stop_price:
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = tsl_line
            return
        if s1 and s2 and s3 and (flat or (self.portfolio.is_net_long(iid) and c > self._stop_price)):
            if flat:
                self._open(c, OrderSide.BUY)
                self._stop_price = tsl_line
            elif self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)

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
