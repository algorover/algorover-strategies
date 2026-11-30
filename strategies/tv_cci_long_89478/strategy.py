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
        self.length = length
        self._avg_gain = _Rma(length)
        self._avg_loss = _Rma(length)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._avg_gain.update(max(ch, 0.0))
        l = self._avg_loss.update(max(-ch, 0.0))
        if g is None or l is None:
            return None
        if l == 0:
            return 100.0
        rs = g / l
        return 100.0 - 100.0 / (1.0 + rs)


class _MacdLine:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.delta: float | None = None

    def update(self, c: float) -> float | None:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return None
        macd = f - s
        sig = self._sig.update(macd)
        if sig is None:
            return None
        self.delta = macd - sig
        return self.delta


def stoch_k(highs: list[float], lows: list[float], c: float, n: int) -> float | None:
    if len(highs) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (c - ll) / (hh - ll)


def fractal_res(highs: list[float], lows: list[float], pattern: int) -> int:
    need = pattern * 2 + 2
    if len(highs) < need:
        return 0
    p = pattern + 1
    pivot = highs[p]
    okl = all(highs[i] < highs[i + 1] for i in range(pattern, 0, -1))
    okr = all(highs[i] < highs[i - 1] for i in range(pattern + 2, pattern * 2 + 2))
    if okl and okr:
        if len(highs) > p + 1 and highs[p] != highs[p + 1]:
            return 1
        return 1
    pivot_l = lows[p]
    okl2 = all(lows[i] > lows[i + 1] for i in range(pattern, 0, -1))
    okr2 = all(lows[i] > lows[i - 1] for i in range(pattern + 2, pattern * 2 + 2))
    if okl2 and okr2:
        if len(lows) > p + 1 and lows[p] != lows[p + 1]:
            return -1
        return -1
    return 0
STRATEGY_SLUG = "tv-cci-long-89478"


class CciLong89478Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cci_len: PositiveInt = 20
    loss_pct: PositiveFloat = 0.08
    scart_pct: PositiveFloat = 0.25
    upper: PositiveFloat = 150.0
    lower: float = -150.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_total_exposure_fraction: PositiveFloat = 0.24
    max_equivalent_leverage: PositiveFloat = 10.0


class CciLong89478(Strategy):
    def __init__(self, config: CciLong89478Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: list[float] = []
        self._prev_cci: float | None = None
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _cci(self) -> float | None:
        n = int(self.config.cci_len)
        if len(self._closes) < n:
            return None
        window = self._closes[-n:]
        m = sum(window) / n
        md = sum(abs(x - m) for x in window) / n
        if md == 0:
            return 0.0
        return (window[-1] - m) / (0.015 * md)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, c = bar.open.as_double(), bar.close.as_double()
        self._closes.append(c)
        cci = self._cci()
        if cci is None or self._prev_cci is None:
            self._prev_cci = cci
            return
        scart_lvl = o * (1.0 + float(self.config.scart_pct) / 100.0)
        entry = (
            self._prev_cci < float(self.config.lower)
            and cci > self._prev_cci
            and c > scart_lvl
        )
        if entry and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
        if self.portfolio.is_net_long(iid):
            if cci > float(self.config.upper):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
            elif self._entry is not None and c < self._entry * (1.0 - float(self.config.loss_pct)):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        self._prev_cci = cci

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
