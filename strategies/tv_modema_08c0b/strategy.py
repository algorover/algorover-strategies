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
from collections import deque
from datetime import datetime, timezone


def wma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * x for i, x in enumerate(w)) / denom


class _AtrRma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

    def update(self, x: float) -> float | None:
        if self._pc is None:
            self._pc = x
            return None
        ch = x - self._pc
        self._pc = x
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            return 100.0
        if g == 0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + g / lo)


class _AdxLite:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self.dilen = dilen
        self.adxlen = adxlen
        self._hs: deque[float] = deque(maxlen=dilen + 3)
        self._ls: deque[float] = deque(maxlen=dilen + 3)
        self._cs: deque[float] = deque(maxlen=dilen + 3)
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        n = self.dilen
        if len(self._cs) < n + 2:
            return None
        hs, ls, cs = list(self._hs), list(self._ls), list(self._cs)
        plus = minus = trsum = 0.0
        for i in range(-n, 0):
            up = hs[i] - hs[i - 1]
            down = ls[i - 1] - ls[i]
            plus += up if up > down and up > 0 else 0.0
            minus += down if down > up and down > 0 else 0.0
            trsum += max(hs[i] - ls[i], abs(hs[i] - cs[i - 1]), abs(ls[i] - cs[i - 1]))
        if trsum == 0:
            return self.adx
        pdi = 100.0 * plus / trsum
        mdi = 100.0 * minus / trsum
        dx = abs(pdi - mdi) / (pdi + mdi) * 100.0 if (pdi + mdi) else 0.0
        if self.adx is None:
            self.adx = dx
        else:
            self.adx = (self.adx * (self.adxlen - 1) + dx) / self.adxlen
        return self.adx
STRATEGY_SLUG = "tv-modema-08c0b"


class Modema08c0bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    divisor: PositiveInt = 4
    use_modulo: bool = True
    ma_len: PositiveInt = 70
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 4.0
    tp_rr: PositiveFloat = 1.0
    reverse: bool = False
    allow_dpr: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class Modema08c0b(Strategy):
    def __init__(self, config: Modema08c0bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema: float | None = None
        self._atr = _AtrRma(int(config.atr_len))
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._tp_price: float | None = None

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
        iid = self.config.instrument_id
        h, l, c, o = bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.open.as_double()
        self._ema = ema_step(self._ema, c, int(self.config.ma_len))
        atr = self._atr.update(h, l, c)
        if self._ema is None or atr is None:
            return
        ohlc4 = (o + h + l + c) / 4.0
        even = int(round(c)) % int(self.config.divisor) == 0
        use_mod = bool(self.config.use_modulo)
        buy = (even if use_mod else True) and c > self._ema
        sell = (even if use_mod else True) and c < self._ema
        if self.config.reverse:
            buy, sell = sell, buy
        if buy:
            if self.config.allow_dpr or (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                if self.portfolio.is_net_short(iid):
                    self.close_all_positions(iid, reduce_only=True)
                if not self.portfolio.is_net_long(iid):
                    self._open(c, OrderSide.BUY)
                    self._entry = c
                    self._stop_price = ohlc4 - atr * float(self.config.atr_mult)
                    risk = c - self._stop_price
                    self._tp_price = c + risk * float(self.config.tp_rr)
        if sell:
            if self.config.allow_dpr or (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid, reduce_only=True)
                if not self.portfolio.is_net_short(iid):
                    self._open(c, OrderSide.SELL)
                    self._entry = c
                    self._stop_price = ohlc4 + atr * float(self.config.atr_mult)
                    risk = self._stop_price - c
                    self._tp_price = c - risk * float(self.config.tp_rr)
        if self.portfolio.is_net_long(iid) and self._stop_price is not None:
            if l <= self._stop_price or (self._tp_price is not None and h >= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._tp_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price is not None:
            if h >= self._stop_price or (self._tp_price is not None and l <= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._tp_price = None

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
