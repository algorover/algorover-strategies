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
from datetime import datetime, timedelta, timezone


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def _erf(x: float) -> float:
    t = 1.0 / (1.0 + 0.5 * abs(x))
    ans = 1.0 - t * math.exp(
        -x * x
        - 1.26551223
        + t
        * (
            1.00002368
            + t
            * (
                0.37409196
                + t
                * (
                    0.09678418
                    + t
                    * (
                        -0.18628806
                        + t
                        * (
                            0.27886807
                            + t
                            * (
                                -1.13520398
                                + t
                                * (
                                    1.48851587
                                    + t
                                    * (
                                        -0.82215223
                                        + t * (0.17087277)
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    return ans if x >= 0 else -ans


def fisher_stoch_rvi(
    signal_hist: list[float],
    rvi: float,
    length: int,
    rvi_vals: list[float],
) -> float | None:
    if len(rvi_vals) < length + 3:
        return None
    window = rvi_vals[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        val1 = 0.5
    else:
        val1 = (rvi - lo) / (hi - lo)
    rvi_series = rvi_vals[-4:]
    while len(rvi_series) < 4:
        rvi_series.insert(0, rvi_series[0] if rvi_series else 0.0)
    val2 = (4 * rvi_series[-1] + 3 * rvi_series[-2] + 2 * rvi_series[-3] + rvi_series[-4]) / 10.0
    denom = 1.0 - 1.98 * (val2 - 0.5)
    if denom <= 0:
        return 0.0
    num = 1.0 + 1.98 * (val2 - 0.5)
    return 0.5 * math.log(num / denom) / 2.64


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


def pivot_high_at(highs: list[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    center = len(highs) - right - 1
    pivot = highs[center]
    window = highs[center - left : center + right + 1]
    if not window:
        return None
    if pivot >= max(window):
        return pivot
    return None


def pivot_low_at(lows: list[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    center = len(lows) - right - 1
    pivot = lows[center]
    window = lows[center - left : center + right + 1]
    if not window:
        return None
    if pivot <= min(window):
        return pivot
    return None


class _TraditionalRenko:
    def __init__(self, brick: float) -> None:
        self.brick = brick
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, close: float) -> tuple[float, float]:
        if self.value is None:
            self.value = close
            self.prev = close
            return close, close
        out = self.value
        if close >= self.value + self.brick:
            steps = int((close - self.value) // self.brick)
            self.value += steps * self.brick
        elif close <= self.value - self.brick:
            steps = int((self.value - close) // self.brick)
            self.value -= steps * self.brick
        prev = self.prev if self.prev is not None else out
        self.prev = self.value
        return self.value, prev


def utc_hour_minute(ts_ns: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    dt3 = dt + timedelta(hours=3)
    return dt3.hour, dt3.minute
STRATEGY_SLUG = "tv-donch-rac8"


class DonchRac8Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class DonchRac8(Strategy):
    def __init__(self, config: DonchRac8Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=512)
        self._prev_hi: float | None = None
        self._prev_lo: float | None = None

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
        h, l = bar.high.as_double(), bar.low.as_double()
        self._highs.append(h)
        self._lows.append(l)
        n = int(self.config.period)
        hi = max(list(self._highs)[-n:]) if len(self._highs) >= n else None
        lo = min(list(self._lows)[-n:]) if len(self._lows) >= n else None
        if hi is None or lo is None or self._prev_hi is None or self._prev_lo is None:
            self._prev_hi, self._prev_lo = hi, lo
            return
        mid = 0.5 * (hi + lo)
        if c > self._prev_hi:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if c < self._prev_lo:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and c < mid:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and c > mid:
            self.close_all_positions(iid, reduce_only=True)
        self._prev_hi, self._prev_lo = hi, lo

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
