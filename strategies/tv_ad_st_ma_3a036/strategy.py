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
from datetime import datetime, timedelta, timezone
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
    weights = list(range(1, length + 1))
    return sum(w * v for w, v in zip(weights, window)) / sum(weights)


def hma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    diff = 2.0 * w_half - w_full
    seq = values[:-1] + [diff]
    return wma_tail(seq, sqrt_l)


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None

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
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def utc_day_key(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.year * 10000 + dt.month * 100 + dt.day


def utc_dow(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).weekday()


def ny_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def ny_day_key(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.year * 10000 + dt.month * 100 + dt.day


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class _CustomSupertrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self.factor = factor
        self._atr = _Atr(atr_len)
        self._final_up = self._final_dn = None
        self._prev_st_src = None
        self.st_dir = 1
        self.st_line = 0.0

    def update(self, st_src: float, h: float, l: float, c: float) -> tuple[float, int]:
        atr = self._atr.update(h, l, c)
        if atr is None or self._prev_st_src is None:
            self._prev_st_src = st_src
            return 0.0, self.st_dir
        upper = st_src + self.factor * atr
        lower = st_src - self.factor * atr
        if self._final_up is None:
            self._final_up, self._final_dn = upper, lower
        else:
            prev_up, prev_dn = self._final_up, self._final_dn
            self._final_up = upper if upper < prev_up or self._prev_st_src > prev_up else prev_up
            self._final_dn = lower if lower > prev_dn or self._prev_st_src < prev_dn else prev_dn
        if self.st_dir == -1 and st_src > self._final_up:
            self.st_dir = 1
        elif self.st_dir == 1 and st_src < self._final_dn:
            self.st_dir = -1
        self.st_line = self._final_dn if self.st_dir == 1 else self._final_up
        self._prev_st_src = st_src
        return self.st_line, self.st_dir


def highest_shifted(vals: list[float], n: int) -> float | None:
    if len(vals) < n + 1:
        return None
    return max(vals[-(n + 1) : -1])


def lowest_shifted(vals: list[float], n: int) -> float | None:
    if len(vals) < n + 1:
        return None
    return min(vals[-(n + 1) : -1])


def wma_series(vals: list[float], n: int) -> float | None:
    if len(vals) < n:
        return None
    window = vals[-n:]
    weights = list(range(1, n + 1))
    return sum(w * v for w, v in zip(weights, window)) / sum(weights)


def safe_div(num: float, den: float) -> float:
    return 0.0 if den == 0.0 else num / den


def ma_from_tail(kind: str, vals: list[float], length: int) -> float | None:
    if kind == "SMA":
        return sma_tail(vals, length)
    if kind == "EMA":
        return None
    if kind == "WMA":
        return wma_tail(vals, length)
    if kind == "HMA":
        return hma_tail(vals, length)
    return sma_tail(vals, length)
STRATEGY_SLUG = "tv-ad-st-ma-3a036"


class AdStMa3a036Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_atr_period: PositiveInt = 10
    st_factor: PositiveFloat = 3.0
    ma_type: str = "EMA"
    ma_length: PositiveInt = 20
    reverse_mode: bool = False
    use_sl: bool = True
    use_tp: bool = True
    sl_pct: PositiveFloat = 1.0
    tp_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class AdStMa3a036(Strategy):
    def __init__(self, config: AdStMa3a036Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._st = _CustomSupertrend(float(config.st_factor), int(config.st_atr_period))
        self._ema = _Ema(int(config.ma_length))
        self._ma_hist: list[float] = []
        self._ma_p = self._st_p = None
        self._entry: float | None = None
        self._stop_price = self._tp_price = None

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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        hl2 = (h + l) / 2.0
        st_line, _ = self._st.update(hl2, h, l, c)
        ma = self._ema.update(c)
        if self.config.ma_type != "EMA":
            self._ma_hist.append(c)
            ma = ma_from_tail(self.config.ma_type, self._ma_hist, int(self.config.ma_length))
        if ma is None or st_line <= 0:
            return
        cross_up = self._ma_p is not None and crossed_over(self._ma_p, self._st_p or st_line, ma, st_line)
        cross_dn = self._ma_p is not None and crossed_under(self._ma_p, self._st_p or st_line, ma, st_line)
        rev = bool(self.config.reverse_mode)
        long_sig = (cross_dn if rev else cross_up)
        short_sig = (cross_up if rev else cross_dn)
        if self.portfolio.is_net_long(iid) and self._stop_price is not None:
            if l <= self._stop_price or (self._tp_price is not None and h >= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._tp_price = None
        elif self.portfolio.is_net_short(iid) and self._stop_price is not None:
            if h >= self._stop_price or (self._tp_price is not None and l <= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._tp_price = None
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._entry = c
                if bool(self.config.use_sl):
                    self._stop_price = c * (1 - float(self.config.sl_pct) / 100.0)
                if bool(self.config.use_tp):
                    self._tp_price = c * (1 + float(self.config.tp_pct) / 100.0)
        elif short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._entry = c
                if bool(self.config.use_sl):
                    self._stop_price = c * (1 + float(self.config.sl_pct) / 100.0)
                if bool(self.config.use_tp):
                    self._tp_price = c * (1 - float(self.config.tp_pct) / 100.0)
        self._ma_p, self._st_p = ma, st_line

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
