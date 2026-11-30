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
from datetime import datetime
from zoneinfo import ZoneInfo


def donchian(hs: list[float], ls: list[float], length: int) -> float | None:
    if len(hs) < length or len(ls) < length:
        return None
    hh = max(hs[-length:])
    ll = min(ls[-length:])
    return (hh + ll) / 2.0


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / len(window)


def wma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def percentrank_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    v = values[-1]
    less = sum(1 for x in window if x < v)
    return 100.0 * less / length


def rvs(x: float) -> float:
    e2 = math.exp(2.0 * x)
    return (e2 - 1.0) / (e2 + 1.0) if math.isfinite(e2) else 0.0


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


def tema_once(values: deque[float], length: int) -> float | None:
    if len(values) < length + 2:
        return None
    e1 = e2 = e3 = None
    for x in values:
        e1 = ema_step(e1, x, length)
        if e1 is None:
            continue
        e2 = ema_step(e2, e1, length)
        if e2 is None:
            continue
        e3 = ema_step(e3, e2, length)
    return e3


def et_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def utc_hour(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC")).hour


def utc_date_key(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC")).date().isoformat()
STRATEGY_SLUG = "tv-ict-liq-93143"


class IctLiq93143Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sl_buffer_frac: PositiveFloat = 0.0003
    tp1_rr: PositiveFloat = 1.5
    tp2_rr: PositiveFloat = 3.0
    swing_length: PositiveInt = 10
    use_london: bool = True
    use_swing: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class IctLiq93143(Strategy):
    def __init__(self, config: IctLiq93143Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._hs: deque[float] = deque(maxlen=512)
        self._ls: deque[float] = deque(maxlen=512)
        self._day_key: str | None = None
        self._pd_high: float | None = None
        self._pd_low: float | None = None
        self._day_high = self._day_low = None
        self._a_high = self._a_low = None
        self._a_locked = False
        self._l_high = self._l_low = None
        self._l_locked = False
        self._stop_price: float | None = None
        self._tp1_price: float | None = None
        self._tp2_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _in_asian(self, hour: int) -> bool:
        return 0 <= hour < 8

    def _in_london(self, hour: int) -> bool:
        return 8 <= hour < 12

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        hour = utc_hour(bar.ts_event)
        day_key = utc_date_key(bar.ts_event)
        if self._day_key != day_key:
            self._pd_high = self._day_high
            self._pd_low = self._day_low
            self._day_key = day_key
            self._day_high = h
            self._day_low = l
            self._a_high = self._a_low = None
            self._a_locked = False
            self._l_high = self._l_low = None
            self._l_locked = False
        else:
            self._day_high = max(self._day_high or h, h)
            self._day_low = min(self._day_low or l, l)
        self._hs.append(h)
        self._ls.append(l)
        if self._in_asian(hour):
            self._a_high = h if self._a_high is None else max(self._a_high, h)
            self._a_low = l if self._a_low is None else min(self._a_low, l)
        elif not self._a_locked and self._a_high is not None:
            self._a_locked = True
        if self._in_london(hour):
            self._l_high = h if self._l_high is None else max(self._l_high, h)
            self._l_low = l if self._l_low is None else min(self._l_low, l)
        elif not self._l_locked and self._l_high is not None:
            self._l_locked = True
        sl = int(self.config.swing_length)
        sw_high = max(list(self._hs)[-sl - 1 : -1]) if len(self._hs) > sl else None
        sw_low = min(list(self._ls)[-sl - 1 : -1]) if len(self._ls) > sl else None
        asian_ssl = self._a_locked and l < (self._a_low or l) and c > (self._a_low or c)
        asian_bsl = self._a_locked and h > (self._a_high or h) and c < (self._a_high or c)
        pd_ssl = self._pd_low is not None and l < self._pd_low and c > self._pd_low
        pd_bsl = self._pd_high is not None and h > self._pd_high and c < self._pd_high
        london_ssl = (
            self.config.use_london
            and self._l_locked
            and l < (self._l_low or l)
            and c > (self._l_low or c)
        )
        london_bsl = (
            self.config.use_london
            and self._l_locked
            and h > (self._l_high or h)
            and c < (self._l_high or c)
        )
        swing_ssl = (
            self.config.use_swing and sw_low is not None and l < sw_low and c > sw_low
        )
        swing_bsl = (
            self.config.use_swing and sw_high is not None and h > sw_high and c < sw_high
        )
        go_long = asian_ssl or pd_ssl or london_ssl or swing_ssl
        go_short = asian_bsl or pd_bsl or london_bsl or swing_bsl
        buf = c * float(self.config.sl_buffer_frac)
        if self._stop_price:
            if self.portfolio.is_net_long(iid) and (
                l <= self._stop_price or (self._tp2_price and h >= self._tp2_price)
            ):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp1_price = self._tp2_price = None
            elif self.portfolio.is_net_short(iid) and (
                h >= self._stop_price or (self._tp2_price and l <= self._tp2_price)
            ):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp1_price = self._tp2_price = None
        if go_long and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_price = l - buf
            r = abs(c - self._stop_price)
            self._tp1_price = c + r * float(self.config.tp1_rr)
            self._tp2_price = c + r * float(self.config.tp2_rr)
            self._open(c, OrderSide.BUY)
        elif go_short and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_price = h + buf
            r = abs(self._stop_price - c)
            self._tp1_price = c - r * float(self.config.tp1_rr)
            self._tp2_price = c - r * float(self.config.tp2_rr)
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
