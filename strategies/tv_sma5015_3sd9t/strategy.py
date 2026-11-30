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


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.prev_line: float | None = None
        self.prev_sig: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        self._fast.update(c)
        self._slow.update(c)
        if self._fast.v is None or self._slow.v is None:
            return None, None
        line = self._fast.v - self._slow.v
        self._sig.update(line)
        sig = self._sig.v
        if sig is None:
            return None, None
        out = (line, sig)
        self.prev_line, self.prev_sig = line, sig
        return line, sig


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    weights = range(1, length + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


class _TsiDual:
    def __init__(self, long_len: int, short_len: int, sig_len: int) -> None:
        self._ema_pc = _Ema(long_len)
        self._ema_pc2 = _Ema(short_len)
        self._ema_abs = _Ema(long_len)
        self._ema_abs2 = _Ema(short_len)
        self._sig = _Ema(sig_len)
        self.prev_blue: float | None = None
        self.prev_red: float | None = None
        self._pc: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        if self._pc is None:
            self._pc = c
            return None, None
        pc = c - self._pc
        self._pc = c
        a = self._ema_pc.update(pc)
        if a is None:
            return None, None
        b = self._ema_pc2.update(a)
        if b is None:
            return None, None
        aa = self._ema_abs.update(abs(pc))
        if aa is None:
            return None, None
        ab = self._ema_abs2.update(aa)
        if ab is None or ab == 0:
            return None, None
        blue = 100.0 * b / ab
        red = self._sig.update(blue)
        if red is None:
            return None, None
        out = (blue, red)
        self.prev_blue, self.prev_red = blue, red
        return blue, red


class _Vortex:
    def __init__(self, period: int) -> None:
        self.period = period
        self._trs: deque[float] = deque(maxlen=period)
        self._vmp: deque[float] = deque(maxlen=period)
        self._vmm: deque[float] = deque(maxlen=period)
        self._prev_h: float | None = None
        self._prev_l: float | None = None
        self.prev_vip: float | None = None
        self.prev_vim: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, float | None]:
        if self._prev_h is None:
            self._prev_h, self._prev_l = h, l
            return None, None
        tr = max(h - l, abs(h - self._prev_l), abs(l - self._prev_h))
        self._trs.append(tr)
        self._vmp.append(abs(h - self._prev_l))
        self._vmm.append(abs(l - self._prev_h))
        self._prev_h, self._prev_l = h, l
        if len(self._trs) < self.period:
            return None, None
        str_sum = sum(self._trs)
        if str_sum == 0:
            return None, None
        vip = sum(self._vmp) / str_sum
        vim = sum(self._vmm) / str_sum
        self.prev_vip, self.prev_vim = vip, vim
        return vip, vim


def utc_hm(ts_ns: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour, dt.minute


def orb_session_flags(ts_ns: int, start_h: int, start_m: int, end_h: int, end_m: int, cut_h: int, cut_m: int) -> tuple[bool, bool, bool]:
    h, m = utc_hm(ts_ns)
    hm = h * 60 + m
    orb_start = start_h * 60 + start_m
    orb_end = end_h * 60 + end_m
    cut = cut_h * 60 + cut_m
    in_orb = orb_start <= hm < orb_end
    in_entry = orb_end <= hm < cut
    day_key = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).date().toordinal()
    return in_orb, in_entry, day_key
STRATEGY_SLUG = "tv-sma5015-3sd9t"


class Sma50153sd9tConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma: PositiveInt = 50
    slow_sma: PositiveInt = 200
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class Sma50153sd9t(Strategy):
    def __init__(self, config: Sma50153sd9tConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: list[float] = []
        self._pf = self._ps = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        self._closes.append(c)
        f = sma_tail(self._closes, int(self.config.fast_sma))
        s = sma_tail(self._closes, int(self.config.slow_sma))
        pf, ps = self._pf, self._ps
        if f is None or s is None or pf is None or ps is None:
            self._pf, self._ps = f, s
            return
        if crossed_over(pf, ps, f, s):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
        if crossed_under(pf, ps, f, s):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.SELL)
        self._pf, self._ps = f, s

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
