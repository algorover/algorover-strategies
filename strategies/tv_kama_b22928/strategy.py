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

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def highest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(values[-length:])


def lowest_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(values[-length:])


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
        self.v: float | None = None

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
            self.v = 100.0
        else:
            rs = g / lo
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


class _Macd:
    def __init__(self, fast: int = 12, slow: int = 26, sig: int = 9) -> None:
        self._ef = _Ema(fast)
        self._es = _Ema(slow)
        self._sig = _Ema(sig)
        self.line = self.signal = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        ef = self._ef.update(c)
        es = self._es.update(c)
        if ef is None or es is None:
            return None, None
        self.line = ef - es
        sg = self._sig.update(self.line)
        if sg is None:
            return self.line, None
        self.signal = sg
        return self.line, sg


class _Dmi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tr = self._pdm = self._mdm = 0.0
        self._adx_seed: list[float] = []
        self.di_plus = self.di_minus = self.adx = 0.0
        self._ready = False
        self._ph = self._pl = self._pc = None

    def update(self, h: float, l: float, c: float) -> bool:
        if self._pc is None:
            self._ph, self._pl, self._pc = h, l, c
            return False
        ph, pl, pc = self._ph, self._pl, self._pc
        self._ph, self._pl, self._pc = h, l, c
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if self._tr == 0.0:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            return False
        self._tr = self._tr - self._tr / self.n + tr
        self._pdm = self._pdm - self._pdm / self.n + pdm
        self._mdm = self._mdm - self._mdm / self.n + mdm
        if self._tr == 0:
            return self._ready
        self.di_plus = 100.0 * self._pdm / self._tr
        self.di_minus = 100.0 * self._mdm / self._tr
        dx = abs(self.di_plus - self.di_minus) / max(self.di_plus + self.di_minus, 1e-12) * 100.0
        self._adx_seed.append(dx)
        if len(self._adx_seed) < self.n:
            return False
        self.adx = sum(self._adx_seed[-self.n :]) / self.n
        self._ready = True
        return True


def aroon_pair(highs: list[float], lows: list[float], length: int) -> tuple[float, float]:
    n = length + 1
    wh = highs[-n:]
    wl = lows[-n:]
    hi_i = max(range(n), key=lambda i: wh[i])
    lo_i = min(range(n), key=lambda i: wl[i])
    up = 100.0 * (n - 1 - hi_i + length) / float(length)
    dn = 100.0 * (n - 1 - lo_i + length) / float(length)
    return up, dn


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def utc_day_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d")


def ams_session_min(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Europe/Amsterdam"))
    return dt.hour * 60 + dt.minute


def session_minutes_pkt(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Karachi"))
    return dt.hour * 60 + dt.minute


def pkt_day_key(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Karachi"))
    return dt.year * 10000 + dt.month * 100 + dt.day


def near_level(a: float | None, b: float | None, tol: float) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


class _PivotStore:
    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.right = right
        self._hs: deque[float] = deque(maxlen=left + right + 1)
        self._ls: deque[float] = deque(maxlen=left + right + 1)
        self.res: float | None = None
        self.sup: float | None = None

    def update(self, h: float, l: float) -> None:
        self._hs.append(h)
        self._ls.append(l)
        n = self.left + self.right + 1
        if len(self._hs) < n:
            return
        hs = list(self._hs)
        ls = list(self._ls)
        mid = self.left
        if hs[mid] == max(hs) and hs[mid] > hs[mid - 1] and hs[mid] > hs[mid + 1]:
            self.res = hs[mid]
        if ls[mid] == min(ls) and ls[mid] < ls[mid - 1] and ls[mid] < ls[mid + 1]:
            self.sup = ls[mid]


class _KamaState:
    def __init__(self, er_len: int, fast: int, slow: int, dev_len: int) -> None:
        self.er_len = er_len
        self.fast = fast
        self.slow = slow
        self.dev_len = dev_len
        self._closes: deque[float] = deque(maxlen=max(er_len + 5, dev_len + 5))
        self.kama: float | None = None
        self._slope = _Ema(3)
        self.prev_slope: float | None = None
        self.slope: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None, bool, bool, bool]:
        self._closes.append(c)
        if len(self._closes) < self.er_len + 1:
            return None, None, False, False, False
        cs = list(self._closes)
        net = abs(cs[-1] - cs[-1 - self.er_len])
        path = sum(abs(cs[i] - cs[i - 1]) for i in range(-self.er_len, 0))
        er = net / path if path else 0.0
        fast_sc = 2.0 / (self.fast + 1.0)
        slow_sc = 2.0 / (self.slow + 1.0)
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        if self.kama is None:
            self.kama = c
        else:
            self.kama = self.kama + sc * (c - self.kama)
        if len(self._closes) < self.dev_len:
            return self.kama, None, False, False, False
        devs = [(x - self.kama) ** 2 for x in cs[-self.dev_len :]]
        kdev = math.sqrt(sum(devs) / self.dev_len)
        self.prev_slope = self.slope
        raw_slope = self.kama - (cs[-2] if len(cs) >= 2 else self.kama)
        sl = self._slope.update(raw_slope)
        self.slope = sl
        sc_thresh = math.sqrt(slow_sc**2 * fast_sc**2)
        choppy = sc < sc_thresh
        accel = sl is not None and self.prev_slope is not None and sl > self.prev_slope
        is_green = not choppy and sl is not None and sl > 0 and accel and c > self.kama
        is_red = not choppy and sl is not None and sl < 0 and not accel and c < self.kama
        is_gray = not is_green and not is_red
        return self.kama, kdev, is_green, is_red, is_gray
STRATEGY_SLUG = "tv-kama-b22928"

class KamaB22928Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    er_len: PositiveInt = 10
    fast_period: PositiveInt = 2
    slow_period: PositiveInt = 30
    dev_len: PositiveInt = 20
    max_dev: PositiveFloat = 1.5
    use_dev_gate: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class KamaB22928(Strategy):
    def __init__(self, config: KamaB22928Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._kama = _KamaState(
            int(config.er_len),
            int(config.fast_period),
            int(config.slow_period),
            int(config.dev_len),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        _k, dev, green, red, _gray = self._kama.update(c)
        if _k is None or dev is None or dev == 0:
            return
        dist = abs((c - _k) / dev)
        dev_ok = (not self.config.use_dev_gate) or dist <= float(self.config.max_dev)
        if self.portfolio.is_net_long(iid) and red:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and green:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_flat(iid) and green and dev_ok:
            self._open(c, OrderSide.BUY)
        elif self.portfolio.is_flat(iid) and red and dev_ok:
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
