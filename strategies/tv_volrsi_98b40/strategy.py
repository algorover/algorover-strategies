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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    return sum(w) / length


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    m = sum(w) / length
    return math.sqrt(sum((x - m) ** 2 for x in w) / length)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


class _VwapCum:
    def __init__(self) -> None:
        self.pv = 0.0
        self.vol = 0.0

    def update(self, tp: float, vol: float) -> float:
        if vol > 0:
            self.pv += tp * vol
            self.vol += vol
        return self.pv / self.vol if self.vol > 0 else tp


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


def stoch_rsv(highs: deque[float], lows: deque[float], c: float, period: int) -> float | None:
    if len(highs) < period:
        return None
    hh = max(list(highs)[-period:])
    ll = min(list(lows)[-period:])
    if hh == ll:
        return 50.0
    return 100.0 * (c - ll) / (hh - ll)


def combo_entry(iid, strat, pos: int, c: float, reverse: bool) -> None:
    sig = pos
    if reverse:
        if sig == 1:
            sig = -1
        elif sig == -1:
            sig = 1
    if sig == 1:
        if strat.portfolio.is_net_short(iid):
            strat.close_all_positions(iid, reduce_only=True)
        if strat.portfolio.is_flat(iid):
            strat._open(c, OrderSide.BUY)
    elif sig == -1:
        if strat.portfolio.is_net_long(iid):
            strat.close_all_positions(iid, reduce_only=True)
        if strat.portfolio.is_flat(iid):
            strat._open(c, OrderSide.SELL)
    elif not strat.portfolio.is_flat(iid):
        strat.close_all_positions(iid, reduce_only=True)
STRATEGY_SLUG = "tv-volrsi-98b40"


class Volrsi98b40Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 14
    vol_high_len: PositiveInt = 10
    vol_high5_len: PositiveInt = 5
    exit_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Volrsi98b40(Strategy):
    def __init__(self, config: Volrsi98b40Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=128)
        self._vols: deque[float] = deque(maxlen=128)
        self._rsi = _Rsi(int(config.rsi_len))
        self._rsi_hist: deque[float] = deque(maxlen=32)
        self._a = 0
        self._b = 0
        self._c = 0
        self._d = 0
        self._e = 0
        self._f = 0
        self._prev_e = 0
        self._prev_f = 0
        self._prev_a = 0
        self._prev_b = 0
        self._entry_long: float | None = None
        self._entry_short: float | None = None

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
        c = bar.close.as_double()
        v = float(bar.volume)
        self._closes.append(c)
        self._vols.append(v)
        rsi = self._rsi.update(c)
        if rsi is None:
            return
        self._rsi_hist.append(rsi)
        rsi_ema = sma_tail(self._rsi_hist, int(self.config.rsi_len))
        if rsi_ema is None:
            return
        vh10 = max(list(self._vols)[-int(self.config.vol_high_len) :])
        vh5 = max(list(self._vols)[-int(self.config.vol_high5_len) :])
        self._prev_a, self._prev_b = self._a, self._b
        if rsi < 30:
            self._a = 1
        if self._prev_a == 1 and 30 < rsi:
            self._a = 2
        if rsi > 70:
            self._b = 1
        if self._prev_b == 1 and rsi < 70:
            self._b = 2
        if vh5 == vh10 and rsi < 30:
            self._c = 1
        if self._c == 1 and rsi < 30:
            self._c = 1
        if vh5 == vh10 and rsi > 70:
            self._d = 1
        if self._d == 1 and rsi > 70:
            self._d = 1
        self._prev_e = self._e
        if self._a == 2 and rsi_ema > rsi:
            self._e = 1
        if self._a == 2 and rsi_ema < rsi:
            self._e = 2
        if self._prev_e == 1 and rsi_ema > rsi:
            self._e = 1
        if self._prev_e == 1 and rsi_ema < rsi:
            self._e = 2
        if self._prev_e == 2 and rsi_ema < rsi:
            self._e = 2
        if self._prev_e == 2 and rsi_ema > rsi:
            self._e = 3
        self._prev_f = self._f
        if self._a == 2 and rsi_ema < rsi:
            self._f = 1
        if self._a == 2 and rsi_ema > rsi:
            self._f = 2
        if self._prev_f == 1 and rsi_ema < rsi:
            self._f = 1
        if self._prev_f == 1 and rsi_ema > rsi:
            self._f = 2
        if self._prev_f == 2 and rsi_ema > rsi:
            self._f = 2
        if self._prev_f == 2 and rsi_ema < rsi:
            self._f = 3
        if self._a == 2 and self._c == 1 and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._entry_long = c
        if self._b == 2 and self._d == 1 and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._entry_short = c
        if self._e == 3 and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_long = None
        if self._f == 3 and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_short = None
        loss = float(self.config.exit_loss_pct) / 100.0
        if self._entry_long is not None and c <= self._entry_long * (1.0 - loss):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_long = None
        if self._entry_short is not None and c >= self._entry_short * (1.0 + loss):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_short = None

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
