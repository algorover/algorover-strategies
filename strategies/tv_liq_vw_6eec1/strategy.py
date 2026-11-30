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

from nautilus_trader.config import PositiveFloat, PositiveInt


def dev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return sum(abs(x - m) for x in window) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    import math

    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    diff = [2.0 * w_half - w_full]
    return wma_tail(diff, sqrt_l)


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


class _EmaState:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = x
            return x
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * x + (1.0 - alpha) * self.value
        return self.value


class _StState:
    def __init__(self, factor: float, atr_n: int) -> None:
        self.factor = factor
        self.atr = _AtrRma(atr_n)
        self.up = 0.0
        self.dn = 0.0
        self.trend = -1
        self.line = 0.0
        self._prev_close: float | None = None
        self._prev_trend = -1

    def step(self, h: float, l: float, c: float) -> tuple[float, int, bool, bool]:
        atr = self.atr.update(h, l, c)
        src = (h + l) / 2.0
        if atr is None or self._prev_close is None:
            self._prev_close = c
            return self.line, self.trend, False, False
        up = src - self.factor * atr
        dn = src + self.factor * atr
        up1, dn1 = self.up, self.dn
        if self._prev_close > up1:
            up = max(up, up1)
        if self._prev_close < dn1:
            dn = min(dn, dn1)
        self._prev_trend = self.trend
        if c > dn1:
            self.trend = 1
        elif c < up1:
            self.trend = -1
        self.line = self.up if self.trend == 1 else self.dn
        bull_flip = self._prev_trend == -1 and self.trend == 1
        bear_flip = self._prev_trend == 1 and self.trend == -1
        self.up, self.dn = up, dn
        self._prev_close = c
        return self.line, self.trend, bull_flip, bear_flip


def cci_value(closes: list[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = closes[-length:]
    src = window[-1]
    ma = sum(window) / length
    dev = dev_tail(window, length)
    if dev is None or dev == 0:
        return None
    return (src - ma) / (0.015 * dev)


def smma_step(prev: float | None, x: float, length: int) -> float:
    if prev is None:
        return x
    return (prev * (length - 1) + x) / length


def tema_tail(closes: list[float], length: int) -> float | None:
    if len(closes) < length * 3:
        return None
    ema = _EmaState(length)
    ema2 = _EmaState(length)
    ema3 = _EmaState(length)
    e1v = e2v = e3v = None
    for c in closes:
        e1v = ema.update(c)
    for _ in closes:
        if e1v is None:
            return None
        e2v = ema2.update(e1v)
    for _ in closes:
        if e2v is None:
            return None
        e3v = ema3.update(e2v)
    if e1v is None or e2v is None or e3v is None:
        return None
    return 3.0 * (e1v - e2v) + e3v


def vwma_tail(closes: list[float], volumes: list[float], length: int) -> float | None:
    if len(closes) < length or len(volumes) < length:
        return None
    cwin = closes[-length:]
    vwin = volumes[-length:]
    denom = sum(vwin)
    if denom == 0:
        return None
    return sum(c * v for c, v in zip(cwin, vwin)) / denom
STRATEGY_SLUG = "tv-liq-vw-6eec1"


class LiqVw6eec1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 150
    atr_len: PositiveInt = 14
    sl_atr: PositiveFloat = 2.2
    tp_atr: PositiveFloat = 4.4
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class LiqVw6eec1(Strategy):
    def __init__(self, config: LiqVw6eec1Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _EmaState(int(config.ema_len))
        self._atr = _AtrRma(int(config.atr_len))
        self._pv = self._vol = 0.0
        self._day_key: int | None = None
        self._day_hi = self._day_lo = 0.0
        self._pd_hi = self._pd_lo = None
        self._traded_day: int | None = None
        self._entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c, v = bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double()
        hl3 = (h + l + c) / 3.0
        self._pv += hl3 * v
        self._vol += v
        vwap = self._pv / self._vol if self._vol > 0 else c
        ema = self._ema.update(c)
        atr = self._atr.update(h, l, c)
        day = bar.ts_event // 86_400_000_000_000
        if self._day_key is None:
            self._day_key, self._day_hi, self._day_lo = day, h, l
        elif day != self._day_key:
            self._pd_hi, self._pd_lo = self._day_hi, self._day_lo
            self._day_key, self._day_hi, self._day_lo = day, h, l
            self._traded_day = None
        else:
            self._day_hi, self._day_lo = max(self._day_hi, h), min(self._day_lo, l)
        if self._pd_hi is None or atr is None:
            return
        bull = c > ema
        bear = c < ema
        long_ok = l < self._pd_lo and c > self._pd_lo and c > vwap
        short_ok = h > self._pd_hi and c < self._pd_hi and c < vwap
        can = self._traded_day != day
        if self._entry and atr:
            if self.portfolio.is_net_long(iid):
                sl, tp = self._entry - float(self.config.sl_atr) * atr, self._entry + float(self.config.tp_atr) * atr
                if l <= sl or h >= tp:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
            elif self.portfolio.is_net_short(iid):
                sl, tp = self._entry + float(self.config.sl_atr) * atr, self._entry - float(self.config.tp_atr) * atr
                if h >= sl or l <= tp:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
        if can and bull and long_ok and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._traded_day = day
        if can and bear and short_ok and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._traded_day = day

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
