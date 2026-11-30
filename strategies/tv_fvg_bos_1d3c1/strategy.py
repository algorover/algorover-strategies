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


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def stoch_series(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    hi, lo = max(values[-n:]), min(values[-n:])
    if hi == lo:
        return 50.0
    return 100.0 * (values[-1] - lo) / (hi - lo)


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


class _TripleEma:
    def __init__(self, r: int, s: int, u: int) -> None:
        self._a = _Ema(r)
        self._b = _Ema(s)
        self._c = _Ema(u)

    def update(self, x: float) -> float | None:
        v1 = self._a.update(x)
        if v1 is None:
            return None
        v2 = self._b.update(v1)
        if v2 is None:
            return None
        return self._c.update(v2)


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


def chicago_session_ok(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/Chicago"))
    t = dt.hour * 60 + dt.minute
    return 8 * 60 + 45 <= t < 10 * 60 + 45

STRATEGY_SLUG = "tv-fvg-bos-1d3c1"


class FvgBos1d3c1Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_len: PositiveInt = 5
    min_fvg_ticks: PositiveInt = 5
    max_fvg_ticks: PositiveInt = 10
    min_mit_pct: PositiveFloat = 50.0
    rr_ratio: PositiveFloat = 3.0
    use_time_filter: bool = True
    slip_frac: PositiveFloat = 0.00001
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class FvgBos1d3c1(Strategy):
    def __init__(self, config: FvgBos1d3c1Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._hs: list[float] = []
        self._ls: list[float] = []
        self._cs: list[float] = []
        self._last_high: float | None = None
        self._last_low: float | None = None
        self._high_taken = True
        self._low_taken = True
        self._trend_dir = 0
        self._struct_dir = 0
        self._struct_level: float | None = None
        self._struct_bar = -1
        self._setups: list[dict] = []
        self._bar_i = 0
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._limit_price: float | None = None
        self._dir = 0
        self._be_moved = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _mintick(self, c: float) -> float:
        return max(c * 1e-5, 0.01)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        mt = self._mintick(c)
        self._bar_i += 1
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        slen = int(self.config.swing_len)
        if len(self._hs) > 2 * slen + 1:
            mid = -slen - 1
            wh, wl = self._hs[mid], self._ls[mid]
            if all(wh >= x for x in self._hs[mid - slen : mid]) and all(
                wh >= x for x in self._hs[mid + 1 : mid + slen + 1]
            ):
                self._last_high = wh
                self._high_taken = False
            if all(wl <= x for x in self._ls[mid - slen : mid]) and all(
                wl <= x for x in self._ls[mid + 1 : mid + slen + 1]
            ):
                self._last_low = wl
                self._low_taken = False
        if self._stop_price and self._entry:
            if self._dir == 1:
                if l <= self._stop_price or (self._limit_price and h >= self._limit_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._stop_price = self._limit_price = self._entry = None
                    self._dir = 0
                    return
                if not self._be_moved and self._limit_price:
                    trig = self._entry + (self._limit_price - self._entry) * 0.5
                    if h >= trig:
                        self._stop_price = self._entry
                        self._be_moved = True
            elif self._dir == -1:
                if h >= self._stop_price or (self._limit_price and l <= self._limit_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._stop_price = self._limit_price = self._entry = None
                    self._dir = 0
                    return
                if not self._be_moved and self._limit_price:
                    trig = self._entry - (self._entry - self._limit_price) * 0.5
                    if l <= trig:
                        self._stop_price = self._entry
                        self._be_moved = True
        bull_break = self._last_high is not None and not self._high_taken and c > self._last_high
        bear_break = self._last_low is not None and not self._low_taken and c < self._last_low
        if bull_break:
            self._high_taken = True
            if self._trend_dir != 1:
                self._trend_dir = 1
            self._struct_dir = 1
            self._struct_level = self._last_high
            self._struct_bar = self._bar_i
        if bear_break:
            self._low_taken = True
            if self._trend_dir != -1:
                self._trend_dir = -1
            self._struct_dir = -1
            self._struct_level = self._last_low
            self._struct_bar = self._bar_i
        if len(self._hs) >= 3:
            h2 = self._hs[-3]
            l0, c1 = l, self._cs[-2]
            mt = self._mintick(c)
            bull_fvg = l0 > h2 and c1 > h2
            bear_fvg = h < self._ls[-3] and c1 < self._ls[-3]
            if bull_fvg:
                top, bot = l0, h2
                ticks = (top - bot) / mt
                elig = (
                    int(self.config.min_fvg_ticks) <= ticks <= int(self.config.max_fvg_ticks)
                    and self._struct_dir == 1
                    and self._bar_i > self._struct_bar
                )
                self._setups.insert(
                    0,
                    {
                        "top": top,
                        "bot": bot,
                        "bull": True,
                        "form": self._bar_i,
                        "mid_low": (self._ls[-2] + self._cs[-2]) / 2.0,
                        "eligible": elig,
                        "mitigated": False,
                        "traded": False,
                    },
                )
            if bear_fvg:
                top, bot = self._ls[-3], h
                ticks = (top - bot) / mt
                elig = (
                    int(self.config.min_fvg_ticks) <= ticks <= int(self.config.max_fvg_ticks)
                    and self._struct_dir == -1
                    and self._bar_i > self._struct_bar
                )
                self._setups.insert(
                    0,
                    {
                        "top": top,
                        "bot": bot,
                        "bull": False,
                        "form": self._bar_i,
                        "mid_high": (self._hs[-2] + self._cs[-2]) / 2.0,
                        "eligible": elig,
                        "mitigated": False,
                        "traded": False,
                    },
                )
        if len(self._setups) > 200:
            self._setups = self._setups[:200]
        long_cand = short_cand = None
        mit = float(self.config.min_mit_pct) / 100.0
        for s in reversed(self._setups):
            if not s["eligible"] or s["traded"] or self._bar_i <= s["form"]:
                continue
            rng = s["top"] - s["bot"]
            if s["bull"]:
                mit_lvl = s["top"] - rng * mit
                if not s["mitigated"] and l <= mit_lvl:
                    s["mitigated"] = True
                if s["mitigated"] and self._struct_dir == 1 and c > s["top"]:
                    if self._struct_level and c > self._struct_level:
                        long_cand = s
                        break
            else:
                mit_lvl = s["bot"] + rng * mit
                if not s["mitigated"] and h >= mit_lvl:
                    s["mitigated"] = True
                if s["mitigated"] and self._struct_dir == -1 and c < s["bot"]:
                    if self._struct_level and c < self._struct_level:
                        short_cand = s
                        break
        time_ok = (not self.config.use_time_filter) or chicago_session_ok(bar.ts_event)
        if time_ok and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and not (long_cand and short_cand):
            slip = float(self.config.slip_frac)
            if long_cand:
                sl = long_cand["mid_low"]
                est = c + slip * c
                risk = est - sl
                if sl and c > sl and risk > mt:
                    tp = est + float(self.config.rr_ratio) * risk
                    long_cand["traded"] = True
                    self._open(c, OrderSide.BUY)
                    self._entry = est
                    self._stop_price = sl
                    self._limit_price = tp
                    self._dir = 1
                    self._be_moved = False
            elif short_cand:
                sl = short_cand["mid_high"]
                est = c - slip * c
                risk = sl - est
                if sl and c < sl and risk > mt:
                    tp = est - float(self.config.rr_ratio) * risk
                    short_cand["traded"] = True
                    self._open(c, OrderSide.SELL)
                    self._entry = est
                    self._stop_price = sl
                    self._limit_price = tp
                    self._dir = -1
                    self._be_moved = False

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
