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


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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


class _SuperTrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._atr = _Atr(atr_len)
        self._factor = factor
        self._upper: float | None = None
        self._lower: float | None = None
        self._dir = 1
        self.value: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int, int]:
        prev_dir = self._dir
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None, prev_dir, self._dir
        hl2 = (h + l) / 2.0
        up = hl2 + self._factor * atr
        dn = hl2 - self._factor * atr
        if self._upper is None:
            self._upper, self._lower = up, dn
        self._upper = min(up, self._upper) if c < self._upper else up
        self._lower = max(dn, self._lower) if c > self._lower else dn
        if self._dir == -1 and c > self._upper:
            self._dir = 1
        elif self._dir == 1 and c < self._lower:
            self._dir = -1
        self.value = self._lower if self._dir == 1 else self._upper
        return self.value, prev_dir, self._dir


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 1
        self._ready = False

    def update(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        if not self._ready:
            self.psar = l
            self.ep = h
            self.trend = 1
            self._ready = True
            return self.psar, self.trend
        prev_psar = self.psar
        prev_trend = self.trend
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
            self.psar = max(prev_psar - self.af * (prev_psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar, self.trend


def vwma_tail(closes: deque[float], vols: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    c = list(closes)[-length:]
    v = list(vols)[-length:]
    den = sum(v)
    if den == 0:
        return None
    return sum(ci * vi for ci, vi in zip(c, v)) / den


def hull_ma(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    half = max(1, length // 2)
    sq = max(1, int(round(length**0.5)))
    w2 = list(closes)[-length:]
    w1 = w2[-half:]
    wma1 = sum(w * j for j, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
    wma2 = sum(w * j for j, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
    raw = 2 * wma1 - wma2
    return raw
STRATEGY_SLUG = "tv-autoview-nkbs7"


class AutoviewNkbs7Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 2
    rsi_cross: PositiveInt = 12
    pyrl: PositiveInt = 2
    pyre: PositiveInt = 1
    pyrg: PositiveInt = 1000000
    take_profit_pct: PositiveFloat = 0.0125
    stop_loss_pct: PositiveFloat = 0.014
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class AutoviewNkbs7(Strategy):
    def __init__(self, config: AutoviewNkbs7Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=64)
        self._rsi_up = _Rma(int(config.rsi_len))
        self._rsi_dn = _Rma(int(config.rsi_len))
        self._rsi_hist: deque[float] = deque(maxlen=8)
        self._section_longs: int = 0
        self._section_shorts: int = 0
        self._sec_long_conds: int = 0
        self._total_longs: float = 0.0
        self._avg_long: float = 0.0
        self._in_long: bool = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _rsi(self, c: float) -> float | None:
        prev = self._closes[-1] if self._closes else None
        if prev is None:
            return None
        ch = c - prev
        up = self._rsi_up.update(ch if ch > 0 else 0.0)
        dn = self._rsi_dn.update(-ch if ch < 0 else 0.0)
        if up is None or dn is None:
            return None
        if dn == 0:
            return 100.0
        if up == 0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + up / dn))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        rsi = self._rsi(c)
        self._closes.append(c)
        if rsi is None or len(self._rsi_hist) < 1:
            if rsi is not None:
                self._rsi_hist.append(rsi)
            return
        prev_rsi = self._rsi_hist[-1]
        self._rsi_hist.append(rsi)
        ln = float(self.config.rsi_cross)
        long_sig = crossed_under(prev_rsi, ln, rsi, ln)
        short_sig = False
        if long_sig:
            self._section_longs += 1
            self._section_shorts = 0
        pyrl, pyre, pyrg = int(self.config.pyrl), int(self.config.pyre), int(self.config.pyrg)
        long_cond = (
            long_sig
            and (
                self._section_longs <= pyrl
                or self._section_longs >= pyrg
                or self._section_longs == pyre
            )
        )
        if long_cond:
            self._sec_long_conds += 1
            self._total_longs += c
            self._avg_long = self._total_longs / max(1, self._sec_long_conds)
            self._in_long = True
        iid = self.config.instrument_id
        long_tp = c > self._avg_long * (1 + self.config.take_profit_pct) and not long_cond and self._in_long
        long_sl = c < self._avg_long * (1 - self.config.stop_loss_pct) and not long_cond and self._in_long
        if (long_tp or long_sl) and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._in_long = False
            self._avg_long = 0.0
            self._total_longs = 0.0
            self._sec_long_conds = 0
            self._section_longs = 0
        elif long_cond and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.BUY)
        _ = short_sig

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
