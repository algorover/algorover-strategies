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
from datetime import timedelta


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def _barssince(flags: list[bool]) -> int:
    for i in range(len(flags) - 1, -1, -1):
        if flags[i]:
            return len(flags) - 1 - i
    return len(flags)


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


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None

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
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b
STRATEGY_SLUG = "tv-btc-sltp-f835e"


class BtcSltpF835eConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tp_distance: PositiveFloat = 1000.0
    sl_distance: PositiveFloat = 250.0
    be_trigger: PositiveFloat = 500.0
    retracement_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0


class BtcSltpF835e(Strategy):
    def __init__(self, config: BtcSltpF835eConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: list[float] = []
        self._ema150 = _Ema(150)
        self._ps10 = self._ps25 = None
        self._long_active = False
        self._pull_high: float | None = None
        self._retrace: float | None = None
        self._prev_c: float | None = None
        self._entry: float | None = None
        self._be_long = False
        self._be_short = False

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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        if len(self._closes) < 25:
            self._prev_c = c
            return
        s10 = sum(self._closes[-10:]) / 10.0
        s25 = sum(self._closes[-25:]) / 25.0
        ema150 = self._ema150.update(c)
        ps10, ps25 = self._ps10, self._ps25
        if ema150 is None or ps10 is None or ps25 is None:
            self._ps10, self._ps25 = s10, s25
            self._prev_c = c
            return
        long_x = crossed_over(ps10, ps25, s10, s25)
        short_x = crossed_under(ps10, ps25, s10, s25)
        prev_c = self._prev_c if self._prev_c is not None else c
        flat = self.portfolio.is_flat(iid)
        if flat:
            if long_x:
                self._long_active = True
                self._pull_high = h
            if self._long_active and self._pull_high is not None:
                self._pull_high = max(self._pull_high, h)
                self._retrace = self._pull_high * (1.0 - float(self.config.retracement_pct))
                if crossed_over(prev_c, self._retrace, c, self._retrace):
                    self._open(c, OrderSide.BUY)
                    self._entry = c
                    self._long_active = False
                    self._be_long = False
            if short_x and c < ema150:
                self._open(c, OrderSide.SELL)
                self._entry = c
                self._be_short = False
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            if short_x and c < ema150:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._be_long = False
            else:
                entry = self._entry
                if c >= entry + float(self.config.be_trigger):
                    self._be_long = True
                stop = entry if self._be_long else entry - float(self.config.sl_distance)
                if c <= stop or c >= entry + float(self.config.tp_distance):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
                    self._be_long = False
        if self.portfolio.is_net_short(iid) and self._entry is not None:
            entry = self._entry
            if c <= entry - float(self.config.be_trigger):
                self._be_short = True
            stop = entry if self._be_short else entry + float(self.config.sl_distance)
            if c >= stop or c <= entry - float(self.config.tp_distance):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._be_short = False
        if flat:
            self._be_long = self._be_short = False
            if not self._long_active:
                self._pull_high = self._retrace = None
        self._ps10, self._ps25 = s10, s25
        self._prev_c = c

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
