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

from datetime import datetime
from zoneinfo import ZoneInfo


def linreg_tail(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if length == 1:
        return window[-1]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denom = sum((i - x_mean) ** 2 for i in range(length))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


class _EmaSeed:
    def __init__(self, n: int) -> None:
        self.n = n
        self._seed: list[float] = []
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is not None:
            alpha = 2.0 / (self.n + 1)
            self.v = alpha * x + (1.0 - alpha) * self.v
            return self.v
        self._seed.append(x)
        if len(self._seed) < self.n:
            return None
        self.v = sum(self._seed) / self.n
        return self.v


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


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n or len(highs) < n or len(lows) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def pivot_high_at(highs: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(highs) < need:
        return None
    idx = -(right + 1)
    pivot = highs[idx]
    end = idx + right + 1
    window = highs[idx - left :] if end == 0 else highs[idx - left : end]
    if not window:
        return None
    if pivot >= max(window):
        return pivot
    return None


def pivot_low_at(lows: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(lows) < need:
        return None
    idx = -(right + 1)
    pivot = lows[idx]
    end = idx + right + 1
    window = lows[idx - left :] if end == 0 else lows[idx - left : end]
    if not window:
        return None
    if pivot <= min(window):
        return pivot
    return None


def _ny_minutes(ts: datetime) -> int:
    return ts.hour * 60 + ts.minute


def _in_orb_window(ts: datetime) -> bool:
    m = _ny_minutes(ts)
    return 9 * 60 + 30 <= m < 9 * 60 + 45


def _in_trade_window(ts: datetime) -> bool:
    m = _ny_minutes(ts)
    return 9 * 60 + 45 <= m < 16 * 60
STRATEGY_SLUG = "tv-hh-ll-9f28d"


class HhLl9f28dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    var_lo: PositiveInt = 9
    var_hi: PositiveInt = 26
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HhLl9f28d(Strategy):
    def __init__(self, config: HhLl9f28dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=512)
        self._closes: deque[float] = deque(maxlen=512)
        self._g_hist: deque[float] = deque(maxlen=64)
        self._h_hist: deque[float] = deque(maxlen=128)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        lo, hi = int(self.config.var_lo), int(self.config.var_hi)
        if len(self._lows) < hi + lo:
            return
        ls, hs, cs = list(self._lows), list(self._highs), list(self._closes)
        a = min(ls[-lo:])
        b = max(hs[-lo:])
        mid_c = (a + b) / 2.0
        d = min(ls[-hi:])
        e = max(hs[-hi:])
        mid_f = (d + e) / 2.0
        g_now = (mid_c + mid_f) / 2.0
        self._g_hist.append(g_now)
        if len(self._g_hist) <= hi:
            return
        g = self._g_hist[-(hi + 1)]
        hh = max(hs[-hi * 2 :])
        ll = min(ls[-hi * 2 :])
        h_now = (hh + ll) / 2.0
        self._h_hist.append(h_now)
        if len(self._h_hist) <= hi:
            return
        h_lv = self._h_hist[-(hi + 1)]
        long_sig = c > mid_c and c > mid_f and c > g and c > h_lv
        short_sig = c < mid_c and c < mid_f and c < g and c < h_lv
        if long_sig and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif short_sig and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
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
