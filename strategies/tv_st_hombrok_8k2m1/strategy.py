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


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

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
        if lo == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / lo)


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / len(window)


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seg = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * seg[i] for i in range(length)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    half = max(length // 2, 1)
    sq = max(int(math.sqrt(length)), 1)
    if len(values) < length:
        return None
    wma_half = wma_tail(values, half)
    wma_full = wma_tail(values, length)
    if wma_half is None or wma_full is None:
        return None
    diff = [2.0 * wma_half - wma_full]
    return wma_tail(diff + values[-sq:], sq)


class _HombrokSupertrend:
    def __init__(self, mult: float, atr_len: int) -> None:
        self._mult = mult
        self._atr = _AtrRma(atr_len)
        self._trend = 1
        self._trend_up: float | None = None
        self._trend_down: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[int, float | None, float | None]:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return self._trend, self._trend_up, self._trend_down
        hl2 = (h + l) / 2.0
        upper = hl2 - self._mult * atr
        lower = hl2 + self._mult * atr
        prev_up = self._trend_up if self._trend_up is not None else upper
        prev_lo = self._trend_down if self._trend_down is not None else lower
        trend_up = max(upper, prev_up) if c < prev_up else upper
        trend_down = min(lower, prev_lo) if c > prev_lo else lower
        if self._trend == -1 and c > trend_down:
            self._trend = 1
        elif self._trend == 1 and c < trend_up:
            self._trend = -1
        self._trend_up, self._trend_down = trend_up, trend_down
        return self._trend, trend_up, trend_down


class _ClassicSupertrend:
    def __init__(self, mult: float, period: int, use_wilder: bool = True) -> None:
        self._mult = mult
        self._period = period
        self._use_wilder = use_wilder
        self._atr = _AtrRma(period)
        self._tr_hist: deque[float] = deque(maxlen=period)
        self._pc: float | None = None
        self._trend = 1
        self._up: float | None = None
        self._dn: float | None = None
        self._prev_c: float | None = None

    def update(self, h: float, l: float, c: float) -> int | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        self._tr_hist.append(tr)
        if self._use_wilder:
            atr = self._atr.update(h, l, c)
        else:
            atr = sma_tail(self._tr_hist, self._period)
        if atr is None:
            return None
        src = (h + l) / 2.0
        up = src - self._mult * atr
        dn = src + self._mult * atr
        up1 = self._up if self._up is not None else up
        dn1 = self._dn if self._dn is not None else dn
        prev_c = self._prev_c if self._prev_c is not None else c
        up = max(up, up1) if prev_c > up1 else up
        dn = min(dn, dn1) if prev_c < dn1 else dn
        if self._trend == -1 and c > dn1:
            self._trend = 1
        elif self._trend == 1 and c < up1:
            self._trend = -1
        self._up, self._dn = up, dn
        self._prev_c = c
        return self._trend


def utc_hour(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).hour
STRATEGY_SLUG = "tv-st-hombrok-8k2m1"


class StHombrok8k2m1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_mult: PositiveFloat = 3.0
    rsi_period: PositiveInt = 14
    rsi_ob: PositiveInt = 70
    rsi_os: PositiveInt = 30
    vol_mult: PositiveFloat = 1.2
    body_pct_atr: PositiveFloat = 0.3
    rr_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StHombrok8k2m1(Strategy):
    def __init__(self, config: StHombrok8k2m1Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._st = _HombrokSupertrend(float(config.atr_mult), int(config.atr_period))
        self._rsi = _Rsi(int(config.rsi_period))
        self._vols: deque[float] = deque(maxlen=25)
        self._atr = _AtrRma(int(config.atr_period))
        self._stop_price: float | None = None
        self._limit_price: float | None = None
        self._side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _bracket(self, iid: InstrumentId, h: float, l: float) -> None:
        if self._stop_price is None:
            return
        if self._side == OrderSide.BUY:
            if l <= self._stop_price or h >= (self._limit_price or h):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = self._side = None
        elif self._side == OrderSide.SELL:
            if h >= self._stop_price or l <= (self._limit_price or l):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = self._side = None

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c, v = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        atr = self._atr.update(h, l, c)
        trend, _, _ = self._st.update(o, h, l, c)
        rsi = self._rsi.update(c)
        self._vols.append(v)
        if atr is None or rsi is None or len(self._vols) < 20:
            if not self.portfolio.is_flat(iid):
                self._bracket(iid, h, l)
            return
        vol_avg = sum(list(self._vols)[-20:]) / 20.0
        vol_ok = v > vol_avg * float(self.config.vol_mult)
        body_ok = abs(c - o) > atr * float(self.config.body_pct_atr)
        buy = trend == 1 and vol_ok and body_ok and rsi < float(self.config.rsi_ob)
        sell = trend == -1 and vol_ok and body_ok and rsi > float(self.config.rsi_os)
        if not self.portfolio.is_flat(iid):
            self._bracket(iid, h, l)
            return
        if buy:
            self._stop_price = c - atr
            self._limit_price = c + atr * float(self.config.rr_ratio)
            self._side = OrderSide.BUY
            self._open(c, OrderSide.BUY)
        elif sell:
            self._stop_price = c + atr
            self._limit_price = c - atr * float(self.config.rr_ratio)
            self._side = OrderSide.SELL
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
