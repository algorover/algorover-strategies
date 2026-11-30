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


def rsi_from_closes(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    window = list(closes)[-(length + 1) :]
    gains = losses = 0.0
    for i in range(1, len(window)):
        d = window[i] - window[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    h = max(list(highs)[-length:])
    lo = min(list(lows)[-length:])
    c = closes[-1]
    if h == lo:
        return 50.0
    return 100.0 * (c - lo) / (h - lo)


def alma(values: deque[float], *, length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    m = offset * (length - 1)
    s = length / sigma
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0.0:
        return None
    return total / norm


def harm_avg(x: float, y: float, z: float) -> float:
    return 3.0 / (1.0 / x + 1.0 / y + 1.0 / z)


def poly_reg(indices: list[int], prices: list[float]) -> tuple[list[float], float, float, float] | None:
    n = len(prices)
    if n < 3 or n != len(indices):
        return None
    mean_x = sum(indices) / n
    mean_y = sum(prices) / n
    mean_xy = mean_y2 = mean_x2 = mean_x3 = mean_x4 = mean_x2y = 0.0
    for xi, yi in zip(indices, prices):
        mean_xy += xi * yi
        mean_y2 += yi * yi
        mean_x2 += xi * xi
        mean_x3 += xi**3
        mean_x4 += xi**4
        mean_x2y += xi * xi * yi
    mean_xy /= n
    mean_y2 /= n
    mean_x2 /= n
    mean_x3 /= n
    mean_x4 /= n
    mean_x2y /= n
    s_xx = mean_x2 - mean_x * mean_x
    s_xy = mean_xy - mean_x * mean_y
    s_xx2 = mean_x3 - mean_x * mean_x2
    s_x2x2 = mean_x4 - mean_x2 * mean_x2
    s_x2y = mean_x2y - mean_x2 * mean_y
    den = s_xx * s_x2x2 - s_xx2 * s_xx2
    if den == 0:
        return None
    b = (s_xy * s_x2x2 - s_x2y * s_xx2) / den
    c = (s_x2y * s_xx - s_xy * s_xx2) / den
    a = mean_y - b * mean_x - c * mean_x2
    preds: list[float] = []
    max_dev = 0.0
    min_dev = 0.0
    stdev = 0.0
    for xi, yi in zip(indices, prices):
        pred = a + b * xi + c * xi * xi
        preds.append(pred)
        diff = yi - pred
        max_dev = max(max_dev, diff)
        min_dev = min(min_dev, diff)
        stdev += abs(diff)
    return preds, max_dev, min_dev, stdev / n

STRATEGY_SLUG = "tv-ak-trend-1873"


class AkTrend1873Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 3
    slow_len: PositiveInt = 8
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class AkTrend1873(Strategy):
    def __init__(self, config: AkTrend1873Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=config.slow_len + 4)
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        self._closes.append(c)
        self._ema_fast = ema_step(self._ema_fast, c, self.config.fast_len)
        self._ema_slow = ema_step(self._ema_slow, c, self.config.slow_len)
        if self._ema_fast is None or self._ema_slow is None:
            return
        spread = (self._ema_fast - self._ema_slow) * 1.001
        iid = self.config.instrument_id
        if spread > 0 and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.BUY)
        elif spread < 0 and self.portfolio.is_net_long(iid):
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
