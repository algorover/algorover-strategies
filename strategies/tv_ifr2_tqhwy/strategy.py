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


def alma(values: list[float], length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = offset * (length - 1)
    s = length / max(sigma, 1e-9)
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0:
        return None
    return total / norm


def stoch_self(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 0.0
    return 100.0 * (window[-1] - lo) / (hi - lo)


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


class _Sma:
    def __init__(self) -> None:
        pass

    @staticmethod
    def tail(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        window = list(values)[-length:]
        return sum(window) / length


class _Rma:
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


class _Rsi:
    def __init__(self, length: int) -> None:
        self.n = length
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        d = c - self._prev
        self._prev = c
        gain = max(d, 0.0)
        loss = max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain = gain
            self.avg_loss = loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _BlindSupertrend:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _Rma(period)
        self._trend_up: float | None = None
        self._trend_down: float | None = None
        self.trend = 1
        self.tsl: float | None = None
        self._prev_close: float | None = None
        self._prev_tsl: float | None = None

    def update(self, h: float, l: float, c: float) -> None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            self._prev_close = c
            return
        hl2 = (h + l) / 2.0
        up = hl2 - self.factor * atr
        dn = hl2 + self.factor * atr
        if self._trend_up is None:
            trend_up, trend_down = up, dn
        else:
            pc = self._prev_close if self._prev_close is not None else c
            trend_up = max(up, self._trend_up) if pc > self._trend_up else up
            trend_down = min(dn, self._trend_down) if pc < self._trend_down else dn
        prev_dn = self._trend_down
        prev_up = self._trend_up
        if prev_dn is not None and c > prev_dn:
            self.trend = 1
        elif prev_up is not None and c < prev_up:
            self.trend = -1
        self._trend_up, self._trend_down = trend_up, trend_down
        self._prev_tsl = self.tsl
        self.tsl = trend_up if self.trend == 1 else trend_down
        self._prev_close = c


def barssince(cond: bool, idx: int, last: int | None) -> tuple[int | None, int]:
    if cond:
        return idx, 0
    if last is None:
        return None, 10**9
    return last, idx - last


def tcolor_of(dema: float, d2ema: float) -> str:
    if dema > 0 and d2ema > 0:
        return "green"
    if dema > 0 and d2ema < 0:
        return "yellow"
    if dema < 0 and d2ema < 0:
        return "red"
    if dema < 0 and d2ema > 0:
        return "blue"
    return "black"
STRATEGY_SLUG = "tv-ifr2-tqhwy"


class Ifr2TqhwyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_os: PositiveFloat = 25.0
    exit_lookback: PositiveInt = 2
    close_after: PositiveInt = 5
    atr_mult: float = 0.0
    atr_len: PositiveInt = 20
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Ifr2Tqhwy(Strategy):
    def __init__(self, config: Ifr2TqhwyConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._rsi = _Rsi(2)
        self._atr = _Rma(int(config.atr_len))
        self._highs: deque[float] = deque(maxlen=16)
        self._prev_rsi: float | None = None
        self._entry_bar: int | None = None
        self._exit_limit: float | None = None
        self._bar_i = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        rsi_v = self._rsi.update(c)
        atr_v = self._atr.update(h, l, c)
        if rsi_v is None:
            self._bar_i += 1
            return
        entry = False
        if self._prev_rsi is not None:
            entry = crossed_under(self._prev_rsi, float(self.config.rsi_os), rsi_v, float(self.config.rsi_os))
        self._prev_rsi = rsi_v
        if entry and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry_bar = self._bar_i
            look = int(self.config.exit_lookback)
            if len(self._highs) >= look:
                hi = max(list(self._highs)[-look:])
                mult = float(self.config.atr_mult)
                extra = (atr_v or 0.0) * mult
                self._exit_limit = hi + extra
        if self.portfolio.is_net_long(iid):
            if self._exit_limit is not None and h >= self._exit_limit:
                self.close_all_positions(iid, reduce_only=True)
                self._entry_bar = self._exit_limit = None
            elif (
                int(self.config.close_after) > 0
                and self._entry_bar is not None
                and self._bar_i - self._entry_bar >= int(self.config.close_after)
            ):
                self.close_all_positions(iid, reduce_only=True)
                self._entry_bar = self._exit_limit = None
        self._bar_i += 1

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
