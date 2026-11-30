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


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denom = sum((i - x_mean) ** 2 for i in range(length))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def wma_list(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def hma_list(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_list(values, half)
    w_full = wma_list(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_list([2.0 * w_half - w_full], sqrt_l)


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


class _VwapDay:
    def __init__(self) -> None:
        self._day: int | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def update(self, day: int, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = typical * vol
            self._vol = vol
        else:
            self._pv += typical * vol
            self._vol += vol
        if self._vol <= 0:
            return None
        self.value = self._pv / self._vol
        return self.value


class _KahlmanHull:
    def __init__(self, gain: float) -> None:
        self.g = gain / 10000.0
        self.kf = 0.0
        self.velo = 0.0
        self.ready = False

    def update(self, x: float) -> float:
        if not self.ready:
            self.kf = x
            self.ready = True
            return x
        dk = x - self.kf
        smooth = self.kf + dk * math.sqrt(self.g * 2.0)
        self.velo = self.velo + self.g * dk
        self.kf = smooth + self.velo
        return self.kf


class _EmaState:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = ema_step(self.value, x, self.length)
        return float(self.value)


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain, self.avg_loss = gain, loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value
STRATEGY_SLUG = "tv-mon-tr-k185n"


class MonTrK185nConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_len: PositiveInt = 8
    delay_bars: PositiveInt = 1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MonTrK185n(Strategy):
    def __init__(self, config: MonTrK185nConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._opens: deque[float] = deque(maxlen=512)
        self._closes: deque[float] = deque(maxlen=512)
        self._ema34 = _EmaState(34)
        self._prev_ema34: float | None = None
        self._prev_close_open: tuple[float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _choppy(self, ema34: float, prev_ema34: float, avg: float) -> bool:
        y2 = (prev_ema34 - ema34) / max(avg, 1e-9) * 25.0
        c = math.sqrt(1.0 + y2 * y2)
        angle = math.degrees(math.acos(min(1.0, max(-1.0, 1.0 / c))))
        if y2 > 0:
            angle = -angle
        return angle <= -5.0 or (-3.57 < angle <= -2.14) or (-2.14 < angle <= -0.71) or angle >= 5.0

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        d = int(self.config.delay_bars)
        if len(self._opens) < d + int(self.config.ma_len) * 2:
            self._opens.append(o)
            self._closes.append(c)
            self._ema34.update(c)
            return
        o_d = list(self._opens)[-1 - d] if d else o
        c_d = list(self._closes)[-1 - d] if d else c
        closes_for = list(self._closes)[:-d] if d else list(self._closes)
        opens_for = list(self._opens)[:-d] if d else list(self._opens)
        closes_for[-1] = c_d
        opens_for[-1] = o_d
        c_s = dema_step(deque(closes_for), int(self.config.ma_len))
        o_s = dema_step(deque(opens_for), int(self.config.ma_len))
        ema34 = self._ema34.update(c)
        choppy = False
        if self._prev_ema34 is not None and ema34 is not None:
            choppy = self._choppy(ema34, self._prev_ema34, (h + l + c) / 3.0)
        self._prev_ema34 = ema34
        self._opens.append(o)
        self._closes.append(c)
        if c_s is None or o_s is None or self._prev_close_open is None:
            self._prev_close_open = (c_s, o_s) if c_s is not None and o_s is not None else self._prev_close_open
            return
        pc, po = self._prev_close_open
        xlong = crossed_over(po, pc, o_s, c_s)
        xshort = crossed_under(po, pc, o_s, c_s)
        self._prev_close_open = (c_s, o_s)
        if xlong and not choppy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        elif xshort:
            if self.portfolio.is_net_long(iid):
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
