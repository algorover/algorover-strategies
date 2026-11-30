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



class _Atr:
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


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._n = 0

    def update(self, x: float) -> float | None:
        self._n += 1
        if self.v is None:
            if self._n < self.length:
                return None
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Keltner:
    def __init__(self, length: int, mult: float) -> None:
        self._ema = _Ema(length)
        self._atr = _Atr(length)
        self.mult = mult
        self.mid = self.upper = self.lower = None

    def update(self, h: float, l: float, c: float) -> tuple[float, float, float] | None:
        mid = self._ema.update(c)
        atr = self._atr.update(h, l, c)
        if mid is None or atr is None:
            return None
        self.mid = mid
        self.upper = mid + self.mult * atr
        self.lower = mid - self.mult * atr
        return self.mid, self.upper, self.lower


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class _Rsi:
    def __init__(self, length: int) -> None:
        self._up = _Rma(length)
        self._down = _Rma(length)
        self._pc: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        up = self._up.update(max(ch, 0.0))
        down = self._down.update(max(-ch, 0.0))
        if up is None or down is None:
            return None
        if down == 0:
            self.value = 100.0
        elif up == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + up / down)
        return self.value


def hull_ma(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    half = max(1, length // 2)
    w2 = list(closes)[-length:]
    w1 = w2[-half:]
    wma1 = sum(w * j for j, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
    wma2 = sum(w * j for j, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
    return 2 * wma1 - wma2


def hull_from_closes(closes: deque[float], length: int) -> float | None:
    return hull_ma(closes, length)

STRATEGY_SLUG = "tv-red-9c3f9"


class Red9c3f9Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smooth_period: PositiveInt = 2
    correction_pct: PositiveFloat = 0.04
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Red9c3f9(Strategy):
    def __init__(self, config: Red9c3f9Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=120)
        self._dir = 0
        self._peak: float | None = None
        self._trough: float | None = None
        self._smooth_buf: deque[float] = deque(maxlen=8)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _reflected(self, c: float) -> float | None:
        if len(self._closes) < 44:
            return None
        h36 = hull_from_closes(self._closes, 36)
        h44 = hull_from_closes(self._closes, 44)
        if h36 is None or h44 is None:
            return None
        diff = abs(h36 - h44)
        if h36 > h44:
            return h36 + diff
        return h36 - diff

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        self._closes.append(c)
        reflected = self._reflected(c)
        if reflected is None:
            return
        self._smooth_buf.append(reflected)
        sp = int(self.config.smooth_period)
        if len(self._smooth_buf) < sp:
            return
        smooth = hull_from_closes(self._smooth_buf, sp) or reflected
        if self._peak is None:
            self._peak = smooth
        if self._trough is None:
            self._trough = smooth
        rate = float(self.config.correction_pct) * 0.01
        iid = self.config.instrument_id
        if self._dir >= 0:
            if smooth > self._peak:
                self._peak = smooth
            limit = self._peak - (self._peak * rate)
            if smooth <= limit:
                self._dir = -1
                self._trough = smooth
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid, reduce_only=True)
                if not self.portfolio.is_net_short(iid):
                    self._open(c, OrderSide.SELL)
        else:
            if smooth < self._trough:
                self._trough = smooth
            limit = self._trough + (self._trough * rate)
            if smooth >= limit:
                self._dir = 1
                self._peak = smooth
                if self.portfolio.is_net_short(iid):
                    self.close_all_positions(iid, reduce_only=True)
                if not self.portfolio.is_net_long(iid):
                    self._open(c, OrderSide.BUY)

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
