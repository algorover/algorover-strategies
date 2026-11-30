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


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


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


def dema_value(ema1: _Ema, ema2: _Ema, x: float) -> float | None:
    a = ema1.update(x)
    if a is None:
        return None
    b = ema2.update(a)
    if b is None:
        return None
    return 2.0 * a - b


class _Tsi:
    def __init__(self, long_len: int, short_len: int, sig_len: int) -> None:
        self._pc_ema = _Ema(long_len)
        self._pc_ema2 = _Ema(short_len)
        self._abs_ema = _Ema(long_len)
        self._abs_ema2 = _Ema(short_len)
        self._sig = _Ema(sig_len)
        self._pc: float | None = None
        self._prev_tsi = self._prev_sig = None

    def update(self, c: float) -> tuple[float | None, float | None, bool, bool]:
        if self._pc is None:
            self._pc = c
            return None, None, False, False
        ch = c - self._pc
        self._pc = c
        pc_s = self._pc_ema.update(ch)
        if pc_s is None:
            return None, None, False, False
        pc_s = self._pc_ema2.update(pc_s)
        ab_s = self._abs_ema.update(abs(ch))
        if ab_s is None or pc_s is None:
            return None, None, False, False
        ab_s = self._abs_ema2.update(ab_s)
        if ab_s is None or ab_s == 0:
            return None, None, False, False
        tsi = 100.0 * pc_s / ab_s
        sig = self._sig.update(tsi)
        if sig is None:
            return None, None, False, False
        buy = self._prev_tsi is not None and self._prev_sig is not None and crossed_over(self._prev_tsi, self._prev_sig, tsi, sig)
        sell = self._prev_tsi is not None and self._prev_sig is not None and crossed_under(self._prev_tsi, self._prev_sig, tsi, sig)
        self._prev_tsi, self._prev_sig = tsi, sig
        return tsi, sig, buy, sell


def _utc_date(ts_ns: int) -> tuple[int, int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc)
    return dt.year, dt.month, dt.day
STRATEGY_SLUG = "tv-fib-ayn-3caf0"


class FibAyn3caf0Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    low_lb: PositiveInt = 20
    high_lb: PositiveInt = 10
    fib_mid: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class FibAyn3caf0(Strategy):
    def __init__(self, config: FibAyn3caf0Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=32)
        self._highs: deque[float] = deque(maxlen=32)
        self._day_o = self._day_h = self._day_l = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._lows.append(l)
        self._highs.append(h)
        if self._day_o is None:
            self._day_o, self._day_h, self._day_l = o, h, l
        else:
            self._day_h = max(self._day_h, h)
            self._day_l = min(self._day_l, l)
        self._closes.append(c)
        if len(self._lows) < int(self.config.low_lb) + 1:
            return
        low_prev = lowest_tail(list(self._lows)[:-1], int(self.config.low_lb))
        high_prev = highest_tail(list(self._highs)[:-1], int(self.config.high_lb))
        if low_prev is None or high_prev is None or self._day_o is None:
            return
        fib = self._day_o + (self._day_h - self._day_l) * float(self.config.fib_mid)
        long_sig = c > low_prev and c > fib
        short_sig = c < high_prev and c < fib
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
        if short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.SELL)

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
