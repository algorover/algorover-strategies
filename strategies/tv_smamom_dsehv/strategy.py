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
STRATEGY_SLUG = "tv-smamom-dsehv"


class SmamomDsehvConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_len: PositiveInt = 10
    ema_len: PositiveInt = 20
    volume_trigger: PositiveFloat = 10.0
    year_from: PositiveInt = 2019
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmamomDsehv(Strategy):
    def __init__(self, config: SmamomDsehvConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=16)
        self._opens: deque[float] = deque(maxlen=16)
        self._lows: deque[float] = deque(maxlen=16)
        self._vols: deque[float] = deque(maxlen=16)
        self._ema: float | None = None
        self._psma: float | None = None
        self._pema: float | None = None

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
        dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
        if dt.year < int(self.config.year_from):
            return
        iid = self.config.instrument_id
        o, l, c = bar.open.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume)
        self._opens.append(o)
        self._lows.append(l)
        self._closes.append(c)
        self._vols.append(v)
        sl, el = int(self.config.sma_len), int(self.config.ema_len)
        if len(self._closes) < 5:
            return
        sma = sma_tail(self._closes, sl)
        self._ema = ema_step(self._ema, c, el)
        if sma is None or self._ema is None:
            return
        cs = list(self._closes)
        vs = list(self._vols)
        os = list(self._opens)
        ls = list(self._lows)
        vt = float(self.config.volume_trigger)
        enter_3up = (
            sma > self._ema
            and cs[-2] >= cs[-3]
            and cs[-4] >= cs[-5]
            and cs[-3] >= cs[-4]
            and (vs[-2] >= vt or vs[-3] >= vt or vs[-4] >= vt)
        )
        enter_3play = sma > self._ema and cs[-2] > cs[-4] and ls[-3] >= os[-5]
        enter_4play = sma > self._ema and len(cs) >= 6 and cs[-2] > cs[-5] and ls[-3] >= os[-5]
        entry = enter_3up or enter_3play or enter_4play
        exit_sig = (
            self._psma is not None
            and self._pema is not None
            and crossed_under(self._psma, self._pema, sma, self._ema)
        )
        self._psma, self._pema = sma, self._ema
        if entry and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
        if exit_sig and self.portfolio.is_net_long(iid):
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
