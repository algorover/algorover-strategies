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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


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


def hma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    wh = wma_tail(values, half)
    wf = wma_tail(values, length)
    if wh is None or wf is None:
        return None
    return wma_tail([2.0 * wh - wf], sqrt_l)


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


def vwma_tail(prices: list[float], vols: list[float], length: int) -> float | None:
    if len(prices) < length:
        return None
    p = prices[-length:]
    v = vols[-length:]
    denom = sum(v)
    if denom <= 0:
        return None
    return sum(pi * vi for pi, vi in zip(p, v)) / denom


def pivot_high_at(highs: list[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    idx = -(right + 1)
    pivot = highs[idx]
    window = highs[idx - left : idx + right + 1]
    if pivot >= max(window):
        return pivot
    return None


def pivot_low_at(lows: list[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    idx = -(right + 1)
    pivot = lows[idx]
    window = lows[idx - left : idx + right + 1]
    if pivot <= min(window):
        return pivot
    return None


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def tema_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    e1 = e2 = e3 = None
    for x in values:
        e1 = ema_step(e1, x, length)
        e2 = ema_step(e2, e1, length)
        e3 = ema_step(e3, e2, length)
    if e1 is None or e2 is None or e3 is None:
        return None
    return 3.0 * (e1 - e2) + e3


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


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self.period = period
        self._highs: list[float] = []
        self._lows: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) > self.period:
            self._highs = self._highs[-self.period :]
            self._lows = self._lows[-self.period :]
        if len(self._highs) < self.period:
            return None
        self.value = (max(self._highs) + min(self._lows)) / 2.0
        return self.value


class _HeikinAshi:
    def __init__(self) -> None:
        self.ha_o: float | None = None
        self.ha_c: float | None = None
        self.ha_h: float | None = None
        self.ha_l: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        ha_c = (o + h + l + c) / 4.0
        if self.ha_o is None:
            ha_o = (o + c) / 2.0
        else:
            ha_o = (self.ha_o + self.ha_c) / 2.0
        ha_h = max(h, ha_o, ha_c)
        ha_l = min(l, ha_o, ha_c)
        self.ha_o, self.ha_c, self.ha_h, self.ha_l = ha_o, ha_c, ha_h, ha_l
        return ha_o, ha_h, ha_l, ha_c


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _Rma(length)
        self._plus = _Rma(length)
        self._minus = _Rma(length)
        self._adx = _Rma(length)
        self._ph = self._pl = self._pc = None
        self.adx = 0.0
        self.ready = False

    def update(self, h: float, l: float, c: float) -> None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return
        up = h - self._ph
        down = self._pl - l
        plus_dm = up if up > down and up > 0 else 0.0
        minus_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._ph, self._pl, self._pc = h, l, c
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self.ready = True


def ma_point(
    closes: list[float],
    vols: list[float],
    length: int,
    ma_type: str,
) -> float | None:
    if len(closes) < length:
        return None
    if ma_type == "SMA":
        return sma_tail(closes, length)
    if ma_type == "EMA":
        v = None
        for c in closes:
            v = ema_step(v, c, length)
        return v
    if ma_type == "WMA":
        return wma_tail(closes, length)
    if ma_type == "HMA":
        return hma_tail(closes, length)
    if ma_type == "VWMA":
        return vwma_tail(closes, vols, length)
    if ma_type == "RMA":
        r = _Rma(length)
        out = None
        for c in closes:
            out = r.update(c)
        return out if out is not None else r.v
    if ma_type == "TEMA":
        return tema_tail(closes, length)
    return sma_tail(closes, length)


def _combo_flip(iid, strategy, pos: int, c: float, reverse: bool) -> None:
    if reverse:
        if pos == 1:
            pos = -1
        elif pos == -1:
            pos = 1
    if pos == 0:
        if not strategy.portfolio.is_flat(iid):
            strategy.close_all_positions(iid, reduce_only=True)
    elif pos == 1:
        if strategy.portfolio.is_net_short(iid):
            strategy.close_all_positions(iid, reduce_only=True)
        if strategy.portfolio.is_flat(iid):
            strategy._open(c, OrderSide.BUY)
    else:
        if strategy.portfolio.is_net_long(iid):
            strategy.close_all_positions(iid, reduce_only=True)
        if strategy.portfolio.is_flat(iid):
            strategy._open(c, OrderSide.SELL)
STRATEGY_SLUG = "tv-gld-orb-57a54"


class GldOrb57a54Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_len: PositiveInt = 14
    vol_len: PositiveInt = 20
    regime_mult: PositiveFloat = 2.0
    range_mult: PositiveFloat = 2.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class GldOrb57a54(Strategy):
    def __init__(self, config: GldOrb57a54Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _AtrRma(int(config.atr_len))
        self._atrs: list[float] = []
        self._vols: list[float] = []
        self._hs: list[float] = []
        self._ls: list[float] = []
        self._cs: list[float] = []
        self._or_high: float | None = None
        self._or_low: float | None = None
        self._or_ready = False
        self._long_fired = False
        self._day_key: str | None = None
        self._stop_price: float | None = None
        self._limit_price: float | None = None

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
        h, l, c, o = (
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.open.as_double(),
        )
        vol = bar.volume.as_double()
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        atr_v = self._atr.update(h, l, c)
        if atr_v is not None:
            self._atrs.append(atr_v)
        self._vols.append(vol)
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = f"{ts.year}-{ts.month}-{ts.day}"
        if self._day_key != day_key:
            self._day_key = day_key
            self._or_high = self._or_low = None
            self._or_ready = False
            self._long_fired = False
        if ts.weekday() >= 5:
            return
        is_or = ts.hour == 13
        is_entry = ts.hour >= 14 and (ts.hour < 16 or (ts.hour == 16 and ts.minute <= 30))
        is_end = ts.hour == 20 and ts.minute == 0
        if is_or:
            self._or_high = h if self._or_high is None else max(self._or_high, h)
            self._or_low = l if self._or_low is None else min(self._or_low, l)
        if not is_or and self._or_high is not None and not self._or_ready and ts.hour >= 14:
            self._or_ready = True
        if is_end and not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._limit_price = None
        if self._stop_price is not None and self.portfolio.is_net_long(iid):
            if c <= self._stop_price or c >= float(self._limit_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = None
        if atr_v is None or len(self._atrs) < int(self.config.vol_len) or len(self._vols) < int(self.config.vol_len):
            return
        atr_avg = sum(self._atrs[-20:]) / 20.0
        vol_avg = sum(self._vols[-20:]) / 20.0
        if self._or_high is None or self._or_low is None or not self._or_ready:
            return
        or_range = self._or_high - self._or_low
        or_ok = or_range <= atr_v * float(self.config.range_mult)
        regime_ok = atr_v <= atr_avg * float(self.config.regime_mult)
        prev_c = self._cs[-2] if len(self._cs) >= 2 else c
        long_break = (
            is_entry
            and or_ok
            and regime_ok
            and not self._long_fired
            and c > self._or_high
            and prev_c <= self._or_high
            and c > o
            and vol > vol_avg * 1.5
        )
        if long_break and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._long_fired = True
            self._stop_price = c - or_range
            self._limit_price = c + or_range * 2.5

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
