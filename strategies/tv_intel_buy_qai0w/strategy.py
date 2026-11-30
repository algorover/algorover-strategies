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
from zoneinfo import ZoneInfo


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


class _EmaChain:
    def __init__(self, length: int, depth: int) -> None:
        self._layers = [_Ema(length) for _ in range(depth)]

    def update(self, x: float) -> float | None:
        cur: float | None = x
        for layer in self._layers:
            if cur is None:
                return None
            cur = layer.update(cur)
        return cur


def t3_value(close: float, length: int, b: float = 0.7) -> float | None:
    c1 = -b * b * b
    c2 = 3 * b * b + 3 * b * b * b
    c3 = -6 * b * b - 3 * b - 3 * b * b * b
    c4 = 1 + 3 * b + b * b * b + 3 * b * b
    chain6 = _EmaChain(length, 6)
    chain5 = _EmaChain(length, 5)
    chain4 = _EmaChain(length, 4)
    chain3 = _EmaChain(length, 3)
    e6 = chain6.update(close)
    e5 = chain5.update(close)
    e4 = chain4.update(close)
    e3 = chain3.update(close)
    if None in (e6, e5, e4, e3):
        return None
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


class _T3Stream:
    def __init__(self, length: int, b: float = 0.7) -> None:
        self.length = length
        self.b = b
        self._c1 = -b**3
        self._c2 = 3 * b**2 + 3 * b**3
        self._c3 = -6 * b**2 - 3 * b - 3 * b**3
        self._c4 = 1 + 3 * b + b**3 + 3 * b**2
        self._chains = [_EmaChain(length, d) for d in (6, 5, 4, 3)]

    def update(self, x: float) -> float | None:
        vals = [ch.update(x) for ch in self._chains]
        if any(v is None for v in vals):
            return None
        return self._c1 * vals[0] + self._c2 * vals[1] + self._c3 * vals[2] + self._c4 * vals[3]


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


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    n = len(window)
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return window[-1 - offset] if offset < n else window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def erf_approx(x: float) -> float:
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
                                    + t * (-0.82215223 + t * 0.17087277)
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    return ans if x >= 0 else -ans


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self._avg_g: float | None = None
        self._avg_l: float | None = None
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        d = c - self._pc
        self._pc = c
        g, l = max(d, 0.0), max(-d, 0.0)
        if self._avg_g is None:
            self._avg_g, self._avg_l = g, l
            return None
        self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
        self._avg_l = (self._avg_l * (self.n - 1) + l) / self.n
        if self._avg_l == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self._avg_g / self._avg_l)
STRATEGY_SLUG = "tv-intel-buy-qai0w"

class IntelBuyQai0wConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 3.0
    use_tp: PositiveInt = 1
    use_sl: PositiveInt = 1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class IntelBuyQai0w(Strategy):
    INACTIVE, ACTIVELONG = 0, 1

    def __init__(self, config: IntelBuyQai0wConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._trade_state = self.INACTIVE
        self._entry: float | None = None
        self._last_high: float | None = None
        self._last_low_long: float | None = None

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
        buy_gate = True
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and buy_gate and self._trade_state == self.INACTIVE:
            self._open(c, OrderSide.BUY)
            self._trade_state = self.ACTIVELONG
            self._entry = c
            self._last_high, self._last_low_long = h, l
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            self._last_high = h if self._last_high is None or h > self._last_high else self._last_high
            self._last_low_long = l if self._last_low_long is None or l < self._last_low_long else self._last_low_long
            tp = float(self.config.take_profit_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            long_tp = (
                int(self.config.use_tp)
                and self._last_high >= self._entry * (1.0 + tp)
                and l <= self._last_high
            )
            long_sl = int(self.config.use_sl) and l <= self._entry * (1.0 - sl)
            if (long_tp or long_sl) and self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
                self._trade_state = self.INACTIVE
                self._entry = self._last_high = self._last_low_long = None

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
