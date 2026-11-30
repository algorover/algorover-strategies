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
STRATEGY_SLUG = "tv-renko-tr-71153"


class RenkoTr71153Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_len: PositiveInt = 10
    stop_pct: PositiveFloat = 3.0
    take_pct: PositiveFloat = 20.0
    enable_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RenkoTr71153(Strategy):
    def __init__(self, config: RenkoTr71153Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _AtrRma(int(config.atr_len))
        self._renko_close = 0.0
        self._renko_open = 0.0
        self._prev_ro = self._prev_rc = None
        self._stop_price = self._take = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _brick(self, c: float, ref: float, atr: float) -> float:
        if c > ref + atr:
            return ref + atr
        if c < ref - atr:
            return ref - atr
        return ref

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c, o = bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.open.as_double()
        atr = self._atr.update(h, l, c)
        if atr is None:
            return
        if self._renko_close == 0.0:
            self._renko_close = c
            self._renko_open = o
            return
        rc = self._brick(c, self._renko_close, atr)
        ro_calc = self._brick(o, self._renko_open, atr)
        ro = self._renko_open if ro_calc == self._renko_open else ro_calc
        if ro_calc != self._renko_open:
            ro = self._renko_open
        self._renko_close, self._renko_open = rc, ro
        prev_ro, prev_rc = self._prev_ro, self._prev_rc
        self._prev_ro, self._prev_rc = ro, rc
        if prev_ro is None or prev_rc is None:
            return
        buy = prev_ro > prev_rc and ro < rc
        sell = prev_ro < prev_rc and ro > rc
        if self.portfolio.is_net_long(iid) and self._stop_price and (l <= self._stop_price or h >= self._take):
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take = None
        if self.portfolio.is_net_short(iid) and self._stop_price and (h >= self._stop_price or l <= self._take):
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._take = None
        sp, tp = float(self.config.stop_pct) / 100.0, float(self.config.take_pct) / 100.0
        if buy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
                self._stop_price, self._take = ro * (1.0 - sp), ro * (1.0 + tp)
        if sell and self.config.enable_short:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
                self._stop_price, self._take = ro * (1.0 + sp), ro * (1.0 - tp)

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
