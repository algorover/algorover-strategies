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


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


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


class _RsiRma:
    def __init__(self, n: int) -> None:
        self._up = _Rma(n)
        self._dn = _Rma(n)
        self.prev: float | None = None
        self.value: float | None = None
        self.prev_value: float | None = None

    def update(self, src: float) -> float | None:
        if self.prev is None:
            self.prev = src
            return None
        ch = src - self.prev
        self.prev = src
        up_val = self._up.update(max(ch, 0.0))
        dn_val = self._dn.update(max(-ch, 0.0))
        if up_val is None or dn_val is None:
            return None
        self.prev_value = self.value
        if dn_val == 0:
            self.value = 100.0
        elif up_val == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + up_val / dn_val)
        return self.value


class _AtrRma:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


def _combo_flip(iid, strategy, pos: int, c: float, reverse: bool) -> None:
    if reverse:
        if pos == 1:
            pos = -1
        elif pos == -1:
            pos = 1
    flat = not strategy.portfolio.is_net_long(iid) and not strategy.portfolio.is_net_short(iid)
    if pos == 0:
        if not flat:
            strategy.close_all_positions(iid, reduce_only=True)
    elif pos == 1:
        if strategy.portfolio.is_net_short(iid):
            strategy.close_all_positions(iid, reduce_only=True)
        if not strategy.portfolio.is_net_long(iid) and not strategy.portfolio.is_net_short(iid):
            strategy._open(c, OrderSide.BUY)
    else:
        if strategy.portfolio.is_net_long(iid):
            strategy.close_all_positions(iid, reduce_only=True)
        if not strategy.portfolio.is_net_long(iid) and not strategy.portfolio.is_net_short(iid):
            strategy._open(c, OrderSide.SELL)
STRATEGY_SLUG = "tv-st-trnd-e6d72"


class StTrndE6d72Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 92
    factor: PositiveFloat = 4.6
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StTrndE6d72(Strategy):
    def __init__(self, config: StTrndE6d72Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _AtrRma(int(config.atr_period))
        self._band = 0.0
        self._dir = 1
        self._last_dir: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _supertrend(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None
        hl2 = (h + l) / 2.0
        upper = hl2 + float(self.config.factor) * atr
        lower = hl2 - float(self.config.factor) * atr
        if self._dir == 1:
            self._band = max(self._band, lower) if self._band else lower
            if c < self._band:
                self._dir = -1
                self._band = upper
        else:
            self._band = min(self._band, upper) if self._band else upper
            if c > self._band:
                self._dir = 1
                self._band = lower
        return self._band, self._dir

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        st = self._supertrend(h, l, c)
        if st is None:
            return
        st_val, direction = st
        int_dir = -1 if direction == 1 else 1
        is_new = self._last_dir is None or int_dir != self._last_dir
        if is_new:
            self.close_all_positions(iid, reduce_only=True)
            flat = not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)
            if int_dir == -1 and flat:
                self._open(c, OrderSide.BUY)
            elif int_dir == 1 and flat:
                self._open(c, OrderSide.SELL)
            self._last_dir = int_dir
        if self.portfolio.is_net_long(iid) and l <= st_val:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and h >= st_val:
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
