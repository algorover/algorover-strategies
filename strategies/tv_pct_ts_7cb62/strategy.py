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


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.length:
            return None
        return sum(self.buf) / len(self.buf)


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None
        self.buf: deque[float] = deque(maxlen=8)

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            val = 100.0
        else:
            val = 100.0 - 100.0 / (1.0 + g / lo)
        self.buf.append(val)
        return val


class _Atr:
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


class _Vwap:
    def __init__(self) -> None:
        self._tpv = 0.0
        self._vol = 0.0
        self._day: int | None = None

    def update(self, ts_ns: int, tp: float, vol: float) -> float | None:
        day = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).date().toordinal()
        if self._day != day:
            self._day = day
            self._tpv = 0.0
            self._vol = 0.0
        if vol <= 0:
            vol = 1.0
        self._tpv += tp * vol
        self._vol += vol
        return self._tpv / self._vol if self._vol > 0 else None
STRATEGY_SLUG = "tv-pct-ts-7cb62"


class PctTs7cb62Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sell_low: PositiveFloat = 0.035
    trail_arm: PositiveFloat = 0.0065
    trail_pct: PositiveFloat = 0.003
    ema1_len: PositiveInt = 14
    ema2_len: PositiveInt = 22
    ema3_len: PositiveInt = 200
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class PctTs7cb62(Strategy):
    def __init__(self, config: PctTs7cb62Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._e1 = _Ema(int(config.ema1_len))
        self._e2 = _Ema(int(config.ema2_len))
        self._e3 = _Ema(int(config.ema3_len))
        self._e1p: float | None = None
        self._e2p: float | None = None
        self._last_signal = 0
        self._buy_px: float | None = None
        self._tsl_active = False
        self._tsl_running = False
        self._tsl_trigger = 0.0
        self._tsl_stop = 0.0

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
        e1 = self._e1.update(c)
        e2 = self._e2.update(c)
        e3 = self._e3.update(c)
        if None in (e1, e2, e3) or self._e1p is None or self._e2p is None:
            self._e1p, self._e2p = e1, e2
            return
        alert_buy = crossed_over(self._e1p, self._e2p, e1, e2) and c > e3
        buy_alert = False
        if alert_buy and self._last_signal != 1:
            buy_alert = True
            self._last_signal = 1
        if buy_alert:
            self._buy_px = c
            arm = float(self.config.trail_arm)
            self._tsl_trigger = c + c * arm
            self._tsl_active = False
            self._tsl_running = True
            self._tsl_stop = self._tsl_trigger - self._tsl_trigger * float(self.config.trail_pct)
        if self._tsl_running and not self._tsl_active and self._buy_px is not None:
            if c > self._buy_px * (1 + float(self.config.trail_arm)) and c > self._tsl_trigger:
                self._tsl_active = True
                self._tsl_trigger = c
                self._tsl_stop = self._tsl_trigger - self._tsl_trigger * float(self.config.trail_pct)
        if self._tsl_active and c >= self._tsl_trigger:
            self._tsl_trigger = c
            self._tsl_stop = self._tsl_trigger - self._tsl_trigger * float(self.config.trail_pct)
        sell1 = self._tsl_active and c < self._tsl_stop
        sell2 = False
        if self._buy_px is not None:
            sell2 = c < self._buy_px - self._buy_px * float(self.config.sell_low)
        sell_alert = False
        if (sell1 or sell2) and self._last_signal != -1:
            sell_alert = True
            self._last_signal = -1
        if sell_alert:
            self._tsl_active = False
            self._tsl_running = False
        self._e1p, self._e2p = e1, e2
        if buy_alert and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
        if sell_alert and self.portfolio.is_net_long(iid):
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
            emit_order_sizing_rejection(self, reason=str(exc))
