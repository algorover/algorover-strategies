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

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    weights = list(range(1, length + 1))
    return sum(w * v for w, v in zip(weights, window)) / sum(weights)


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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._avg_g = self._avg_l = 0.0
        self._warm = 0
        self.v: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if self._warm < self.n:
            self._avg_g += g
            self._avg_l += l
            self._warm += 1
            if self._warm < self.n:
                return None
            self._avg_g /= self.n
            self._avg_l /= self.n
        else:
            self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
            self._avg_l = (self._avg_l * (self.n - 1) + l) / self.n
        if self._avg_l == 0:
            self.v = 100.0
        else:
            rs = self._avg_g / self._avg_l
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


def tema_value(ema1: _Ema, ema2: _Ema, ema3: _Ema, c: float) -> float | None:
    e1 = ema1.update(c)
    if ema1.v is None:
        return None
    e2v = ema2.update(ema1.v)
    if ema2.v is None:
        return None
    e3v = ema3.update(ema2.v)
    if ema3.v is None:
        return None
    return 3.0 * (ema1.v - ema2.v) + ema3.v
STRATEGY_SLUG = "tv-wh-ma-317ab"

class WhMa317abConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 20
    slow_len: PositiveInt = 50
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 1.5
    rr: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_total_exposure_fraction: PositiveFloat = 0.4
    max_equivalent_leverage: PositiveFloat = 10.0


class WhMa317ab(Strategy):
    def __init__(self, config: WhMa317abConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _Ema(int(config.fast_len))
        self._slow = _Ema(int(config.slow_len))
        self._atr = _Atr(int(config.atr_len))
        self._fast_prev = self._slow_prev = None
        self._long_sl = self._long_tp = self._short_sl = self._short_tp = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._fast.update(c)
        self._slow.update(c)
        self._atr.update(h, l, c)
        if self._fast.v is None or self._slow.v is None or self._fast_prev is None or self._slow_prev is None:
            self._fast_prev, self._slow_prev = self._fast.v, self._slow.v
            return
        long_sig = crossed_over(self._fast_prev, self._slow_prev, self._fast.v, self._slow.v)
        short_sig = crossed_under(self._fast_prev, self._slow_prev, self._fast.v, self._slow.v)
        self._fast_prev, self._slow_prev = self._fast.v, self._slow.v
        atr_v = self._atr._rma.v or 0.0
        sl_dist = atr_v * float(self.config.atr_mult)
        self._long_sl = getattr(self, "_long_sl", None)
        self._long_tp = getattr(self, "_long_tp", None)
        self._short_sl = getattr(self, "_short_sl", None)
        self._short_tp = getattr(self, "_short_tp", None)
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
                self._long_sl, self._long_tp = c - sl_dist, c + sl_dist * float(self.config.rr)
        elif short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.SELL)
                self._short_sl, self._short_tp = c + sl_dist, c - sl_dist * float(self.config.rr)
        if self.portfolio.is_net_long(iid) and self._long_sl and l <= self._long_sl:
            self.close_all_positions(iid, reduce_only=True)
            self._long_sl = self._long_tp = None
        elif self.portfolio.is_net_long(iid) and self._long_tp and h >= self._long_tp:
            self.close_all_positions(iid, reduce_only=True)
            self._long_sl = self._long_tp = None
        if self.portfolio.is_net_short(iid) and self._short_sl and h >= self._short_sl:
            self.close_all_positions(iid, reduce_only=True)
            self._short_sl = self._short_tp = None
        elif self.portfolio.is_net_short(iid) and self._short_tp and l <= self._short_tp:
            self.close_all_positions(iid, reduce_only=True)
            self._short_sl = self._short_tp = None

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
