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
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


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


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.length:
            return None
        return sum(self.buf) / len(self.buf)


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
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
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


def bear_power_value(o: float, h: float, l: float, c: float, prev_c: float) -> float:
    if c < o:
        if prev_c > o:
            return max(c - o, h - l)
        return h - l
    if c > o:
        if prev_c > o:
            return max(prev_c - l, h - c)
        return max(o - l, h - c)
    uw, lw = h - c, c - l
    if uw > lw:
        if prev_c > o:
            return max(prev_c - o, h - l)
        return h - l
    if uw < lw:
        return o - l
    if prev_c < o:
        return max(o - l, h - c)
    return h - l


class _EhlersSmoothedRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=4)
        self._prev_x: float | None = None
        self._ups: deque[float] = deque(maxlen=length)
        self._downs: deque[float] = deque(maxlen=length)
        self.value = 0.0

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < 4:
            return None
        cs = list(self._closes)
        x = (cs[-1] + 2 * cs[-2] + 2 * cs[-3] + cs[-4]) / 6.0
        up = down = 0.0
        if self._prev_x is not None:
            if x > self._prev_x:
                up = x - self._prev_x
            elif x < self._prev_x:
                down = self._prev_x - x
        self._prev_x = x
        self._ups.append(up)
        self._downs.append(down)
        if len(self._ups) < self.length:
            return None
        cu, cd = sum(self._ups), sum(self._downs)
        self.value = cu / (cu + cd) if cu + cd else 0.0
        return self.value
STRATEGY_SLUG = "tv-fcpo-45cae"


class Fcpo45caeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 20
    kdj_period: PositiveInt = 9
    kdj_k: PositiveInt = 5
    kdj_d: PositiveInt = 5
    j_os: PositiveFloat = 20.0
    j_ob: PositiveFloat = 80.0
    macd_fast: PositiveInt = 5
    macd_slow: PositiveInt = 20
    macd_signal: PositiveInt = 5
    stop_frac: PositiveFloat = 0.008
    target_frac: PositiveFloat = 0.008
    max_hold_bars: PositiveInt = 60
    no_new_after: PositiveInt = 1715
    eod_close: PositiveInt = 1745
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Fcpo45cae(Strategy):
    def __init__(self, config: Fcpo45caeConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema_len))
        self._macd_fast = _Ema(int(config.macd_fast))
        self._macd_slow = _Ema(int(config.macd_slow))
        self._sig = _Ema(int(config.macd_signal))
        self._k = self._d = 50.0
        self._ha_o = self._ha_c = None
        self._prev_pc = None
        self._prev_long = self._prev_short = False
        self._entry_bar = -1
        self._stop_price = self._target = None
        self._bar_i = 0
        self._highs: deque[float] = deque(maxlen=64)
        self._lows: deque[float] = deque(maxlen=64)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _j(self, h: float, l: float, c: float) -> float:
        self._highs.append(h)
        self._lows.append(l)
        n = int(self.config.kdj_period)
        if len(self._highs) < n:
            return 50.0
        hh, ll = max(list(self._highs)[-n:]), min(list(self._lows)[-n:])
        rsv = 50.0 if hh == ll else (c - ll) / (hh - ll) * 100.0
        kk, dd = int(self.config.kdj_k), int(self.config.kdj_d)
        self._k = (rsv + (kk - 1) * self._k) / kk
        self._d = (self._k + (dd - 1) * self._d) / dd
        return 3.0 * self._k - 2.0 * self._d

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._bar_i += 1
        ema = self._ema.update(c)
        j = self._j(h, l, c)
        mf = self._macd_fast.update(c)
        ms = self._macd_slow.update(c)
        macd_bull = False
        if mf is not None and ms is not None:
            ml = mf - ms
            sig = self._sig.update(ml)
            macd_bull = sig is not None and ml > sig
            macd_bear = sig is not None and ml < sig
        else:
            macd_bear = False
        ha_c = (o + h + l + c) / 4.0
        ha_o = ((self._ha_o + self._ha_c) / 2.0) if self._ha_c is not None else (o + c) / 2.0
        self._ha_o, self._ha_c = ha_o, ha_c
        tower_up = self._prev_pc is not None and c > self._prev_pc
        tower_dn = self._prev_pc is not None and c < self._prev_pc
        self._prev_pc = c
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=ZoneInfo("Asia/Kuala_Lumpur"))
        hm = ts.hour * 100 + ts.minute
        session_ok = (ts.hour > 10 or (ts.hour == 10 and ts.minute >= 30)) and ts.hour < 18
        if ema is None:
            return
        long_base = c > ema and j < float(self.config.j_os) and ha_c > ha_o and tower_up and macd_bull
        short_base = c < ema and j > float(self.config.j_ob) and ha_c < ha_o and tower_dn and macd_bear
        long_cond = long_base and c > o
        short_cond = short_base and c < o
        long_sig = long_cond and not self._prev_long
        short_sig = short_cond and not self._prev_short
        self._prev_long, self._prev_short = long_cond, short_cond
        in_no_new = hm >= int(self.config.no_new_after)
        in_eod = hm >= int(self.config.eod_close)
        if long_sig and session_ok and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and not in_no_new:
            self._open(c, OrderSide.BUY)
            self._entry_bar = self._bar_i
            self._stop_price = c * (1.0 - float(self.config.stop_frac))
            self._target = c * (1.0 + float(self.config.target_frac))
        if short_sig and session_ok and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and not in_no_new:
            self._open(c, OrderSide.SELL)
            self._entry_bar = self._bar_i
            self._stop_price = c * (1.0 + float(self.config.stop_frac))
            self._target = c * (1.0 - float(self.config.target_frac))
        if self.portfolio.is_net_long(iid) and self._entry_bar > 0 and self._bar_i > self._entry_bar:
            if l <= (self._stop_price or 0) or h >= (self._target or 0) or (
                int(self.config.max_hold_bars) > 0 and self._bar_i - self._entry_bar >= int(self.config.max_hold_bars)
            ):
                self.close_all_positions(iid, reduce_only=True)
                self._entry_bar = -1
        if self.portfolio.is_net_short(iid) and self._entry_bar > 0 and self._bar_i > self._entry_bar:
            if h >= (self._stop_price or 0) or l <= (self._target or 0) or (
                int(self.config.max_hold_bars) > 0 and self._bar_i - self._entry_bar >= int(self.config.max_hold_bars)
            ):
                self.close_all_positions(iid, reduce_only=True)
                self._entry_bar = -1
        if in_eod and not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_bar = -1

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
