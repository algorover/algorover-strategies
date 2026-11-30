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


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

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
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / lo)


def stoch_rsi_kd(closes: list[float], rsi_len: int, stoch_len: int, k_sm: int, d_sm: int) -> tuple[float | None, float | None]:
    rsi = _Rsi(rsi_len)
    raw: list[float] = []
    for c in closes:
        v = rsi.update(c)
        if v is not None:
            raw.append(v)
    if len(raw) < stoch_len:
        return None, None
    k_series: list[float] = []
    for i in range(stoch_len, len(raw) + 1):
        seg = raw[i - stoch_len : i]
        hh, ll = max(seg), min(seg)
        k_series.append(50.0 if hh == ll else 100.0 * (seg[-1] - ll) / (hh - ll))
    if len(k_series) < k_sm:
        return None, None
    k_s = sma_tail(k_series, k_sm) or k_series[-1]
    d = sma_tail(k_series, d_sm)
    return k_s, d
STRATEGY_SLUG = "tv-sma-sd-878b8"


class SmaSd878b8Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    entry_mult: PositiveFloat = 0.5
    tp2_mult: PositiveFloat = 2.5
    runner_mult: PositiveFloat = 2.0
    ema_len: PositiveInt = 25
    profit_target_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 4.5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmaSd878b8(Strategy):
    def __init__(self, config: SmaSd878b8Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._ema = _Ema(int(config.ema_len))
        self._tp1_done = False
        self._tp2_done = False
        self._runner_armed = False
        self._trade_locked = False
        self._wait_sma_reset = False
        self._closed_below_sma = False
        self._entry_px: float | None = None
        self._bars_above: int = 0
        self._bars_above_sma: int = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _bands(self) -> tuple[float | None, float | None, float | None, float | None]:
        n = int(self.config.bb_len)
        if len(self._closes) < n:
            return None, None, None, None
        cs = list(self._closes)
        basis = sma_tail(cs, n)
        dev = stdev_tail(cs, n)
        if basis is None or dev is None:
            return None, None, None, None
        em = float(self.config.entry_mult)
        t2 = float(self.config.tp2_mult)
        rn = float(self.config.runner_mult)
        return (
            basis + dev * em,
            basis + dev * t2,
            basis + dev * rn,
            basis,
        )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        upper_entry, upper_tp2, upper_runner, basis = self._bands()
        ema = self._ema.update(c)
        if upper_entry is None or basis is None or ema is None:
            return
        if self.portfolio.is_flat(iid):
            self._tp1_done = self._tp2_done = self._runner_armed = False
            self._entry_px = None
        if upper_entry and c > upper_entry:
            self._bars_above += 1
        else:
            self._bars_above = 0
        if basis and c > basis:
            self._bars_above_sma += 1
        else:
            self._bars_above_sma = 0
        if self._wait_sma_reset and self.portfolio.is_flat(iid):
            if c < basis:
                self._closed_below_sma = True
            if self._closed_below_sma and c > basis:
                self._trade_locked = False
                self._wait_sma_reset = False
                self._closed_below_sma = False
        entry_ok = (
            self._bars_above >= 3
            and self._bars_above_sma >= 3
            and self.portfolio.is_flat(iid)
            and not self._trade_locked
        )
        if entry_ok:
            self._open(c, OrderSide.BUY)
            self._entry_px = c
            self._trade_locked = True
            self._tp1_done = self._tp2_done = self._runner_armed = False
        if self.portfolio.is_net_long(iid) and self._entry_px is not None:
            tp1 = self._entry_px * (1.0 + float(self.config.profit_target_pct) / 100.0)
            stop = self._entry_px * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if not self._tp1_done:
                if h >= tp1 or l <= stop:
                    self.close_all_positions(iid, reduce_only=True)
                    self._tp1_done = True
                    self._wait_sma_reset = True
            elif not self._tp2_done and upper_tp2 is not None and h >= upper_tp2:
                self._tp2_done = True
            if self._tp2_done:
                self._runner_armed = True
            runner_stop = upper_runner if self._runner_armed and upper_runner is not None else stop
            if self._runner_armed and l <= runner_stop:
                self.close_all_positions(iid, reduce_only=True)
                self._wait_sma_reset = True
            elif c < ema:
                self.close_all_positions(iid, reduce_only=True)
                self._wait_sma_reset = True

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
