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

from collections import deque
from datetime import datetime, timezone
from math import sqrt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_pop(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = values[-length:]
    m = sum(w) / length
    var = sum((x - m) ** 2 for x in w) / length
    return sqrt(var)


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


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        self.prev = self.value
        if lo == 0:
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def stoch_k(h: float, l: float, c: float, lowest: float, highest: float) -> float:
    denom = highest - lowest
    if denom == 0:
        return 50.0
    return 100.0 * (c - lowest) / denom


def _barssince_flags(flags: deque[bool]) -> int | None:
    if not flags:
        return None
    rev = list(flags)
    for i, v in enumerate(reversed(rev)):
        if v:
            return i
    return None


class _AtrTrail2147:
    def __init__(self, atr_len: int, atr_mult: float) -> None:
        self._rma = _Rma(atr_len)
        self._mult = atr_mult
        self._trail: float | None = None
        self._pos = 0
        self._pc: float | None = None
        self._atr_buf: deque[float] = deque(maxlen=atr_len + 4)

    def update(self, h: float, l: float, c: float, prev_c: float | None) -> tuple[int, float | None]:
        if self._pc is None:
            self._pc = c
            return self._pos, self._trail
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        atr = self._rma.update(tr)
        if atr is None:
            return self._pos, self._trail
        self._atr_buf.append(atr)
        nloss = self._mult * atr
        trail = self._trail if self._trail is not None else 0.0
        if c > trail and prev_c is not None and prev_c > trail:
            trail = max(trail, c - nloss)
        elif c < trail and prev_c is not None and prev_c < trail:
            trail = min(trail, c + nloss)
        elif c > trail:
            trail = c - nloss
        else:
            trail = c + nloss
        if prev_c is not None:
            if prev_c < trail and c > trail:
                self._pos = -1
            elif prev_c > trail and c < trail:
                self._pos = 1
        self._trail = trail
        return self._pos, trail
STRATEGY_SLUG = "tv-lin-mr-77088"


class LinMr77088Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    halflife: PositiveInt = 14
    entry_threshold: PositiveFloat = 2.0
    exit_threshold: PositiveFloat = 0.2
    stop_loss_points: PositiveFloat = 50.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class LinMr77088(Strategy):
    def __init__(self, config: LinMr77088Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._entry_px: float | None = None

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
        h = bar.high.as_double()
        l = bar.low.as_double()
        self._closes.append(c)
        n = int(self.config.halflife)
        if len(self._closes) < n:
            return
        vals = list(self._closes)
        mean = sma_tail(vals, n)
        sd = stdev_pop(vals, n)
        if mean is None or sd is None or sd == 0:
            return
        z = (c - mean) / sd
        if z < -float(self.config.entry_threshold):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
                self._entry_px = c
        elif z > float(self.config.entry_threshold):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
                self._entry_px = c
        if self.portfolio.is_net_long(iid) and z > -float(self.config.exit_threshold):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_px = None
        elif self.portfolio.is_net_short(iid) and z < float(self.config.exit_threshold):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_px = None
        if self._entry_px is not None:
            sl = float(self.config.stop_loss_points)
            if self.portfolio.is_net_long(iid) and l <= self._entry_px - sl:
                self.close_all_positions(iid, reduce_only=True)
                self._entry_px = None
            elif self.portfolio.is_net_short(iid) and h >= self._entry_px + sl:
                self.close_all_positions(iid, reduce_only=True)
                self._entry_px = None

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
