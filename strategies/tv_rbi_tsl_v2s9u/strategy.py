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

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import math


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _RmaSeed:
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


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self.g: float | None = None
        self.l: float | None = None
        self.prev: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self.g is None:
            self.g, self.l = gain, loss
            return None
        self.g = (self.g * (self.n - 1) + gain) / self.n
        self.l = (self.l * (self.n - 1) + loss) / self.n
        if self.l == 0:
            self.value = 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self.g / self.l)
        return self.value


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def zscore_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    sd = stdev_tail(window, length)
    if sd is None or sd <= 0:
        return 0.0
    return (values[-1] - m) / sd


def percentrank_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    v = values[-1]
    less = sum(1 for x in window if x < v)
    return 100.0 * less / length


def et_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def pine_median_series(src: list[float], length: int) -> float | None:
    if len(src) < 1:
        return None
    acc = src[-1]
    for i in range(min(length, len(src) - 1)):
        acc = (acc + src[-2 - i]) / 2.0
    return acc
STRATEGY_SLUG = "tv-rbi-tsl-v2s9u"


class RbiTslV2s9uConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1: PositiveInt = 5
    sig_len: PositiveInt = 5
    stop_pts: PositiveFloat = 300.0
    tp_pts: PositiveFloat = 120.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RbiTslV2s9u(Strategy):
    def __init__(self, config: RbiTslV2s9uConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._rb_buf: deque[float] = deque(maxlen=64)
        self._yn_ema = _Ema(int(config.ma1))
        self._sig_ema = _Ema(int(config.sig_len))
        self._prev_yn: float | None = None
        self._prev_sig: float | None = None
        self._entry: float | None = None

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
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        rng = max(h - l, 1e-9)
        rb = (c - o) / rng
        self._rb_buf.append(rb)
        if len(self._rb_buf) < int(self.config.ma1):
            return
        yn_raw = sum(list(self._rb_buf)[-int(self.config.ma1) :])
        yn = self._yn_ema.update(yn_raw)
        sig = self._sig_ema.update(yn)
        pe, ps = self._prev_yn, self._prev_sig
        entry_px = self._entry
        if entry_px is not None:
            if self.portfolio.is_net_long(iid) and (c >= entry_px + float(self.config.tp_pts) or c <= entry_px - float(self.config.stop_pts)):
                self.close_all_positions(iid)
                self._entry = None
            elif self.portfolio.is_net_short(iid) and (c <= entry_px - float(self.config.tp_pts) or c >= entry_px + float(self.config.stop_pts)):
                self.close_all_positions(iid)
                self._entry = None
        if pe is not None and ps is not None:
            long_sig = crossed_over(pe, ps, yn, sig)
            short_sig = crossed_over(ps, pe, sig, yn)
            if long_sig:
                if self.portfolio.is_net_short(iid):
                    self.close_all_positions(iid)
                if not self.portfolio.is_net_long(iid):
                    self._open(c, OrderSide.BUY)
                    self._entry = c
            if short_sig:
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid)
                if not self.portfolio.is_net_short(iid):
                    self._open(c, OrderSide.SELL)
                    self._entry = c
        self._prev_yn, self._prev_sig = yn, sig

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
