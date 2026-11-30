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
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def linreg_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    n = length
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    num = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return y[-1]
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


def ny_minute(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def utc_hour(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC"))
    return dt.hour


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


class _Sma:
    def __init__(self, n: int) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.buf.maxlen:
            return None
        return sum(self.buf) / len(self.buf)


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


class _MacdHtf:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        self._fast.update(c)
        self._slow.update(c)
        if self._fast.v is None or self._slow.v is None:
            return None, None
        self.line = self._fast.v - self._slow.v
        self._sig.update(self.line)
        self.signal = self._sig.v
        return self.line, self.signal


class _Adx:
    def __init__(self, di_len: int, adx_len: int) -> None:
        self._tr = _Rma(di_len)
        self._pdm = _Rma(di_len)
        self._mdm = _Rma(di_len)
        self._adx = _Rma(adx_len)
        self._ph: float | None = None
        self._pl: float | None = None
        self._pc: float | None = None
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        dn = self._pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        tr_v = self._tr.update(tr)
        pdm_v = self._pdm.update(pdm)
        mdm_v = self._mdm.update(mdm)
        self._ph, self._pl, self._pc = h, l, c
        if tr_v is None or pdm_v is None or mdm_v is None or tr_v == 0:
            return None
        dip = 100 * pdm_v / tr_v
        dim = 100 * mdm_v / tr_v
        dx = abs(dip - dim) / max(dip + dim, 1e-12) * 100
        self.adx = self._adx.update(dx)
        return self.adx


class _SupertrendTv:
    def __init__(self, mult: float, period: int) -> None:
        self.mult = mult
        self._atr = _Atr(period)
        self.trend = 1
        self.up = self.dn = 0.0
        self._up1 = self._dn1 = 0.0
        self._prev_c: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, float]:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None or self._prev_c is None:
            self._prev_c = c
            st = self.dn if self.trend == 1 else self.up
            return self.trend, st
        up = hl2 - self.mult * atr
        up = max(up, self._up1) if self._prev_c > self._up1 else up
        self._up1 = up
        dn = hl2 + self.mult * atr
        dn = min(dn, self._dn1) if self._prev_c < self._dn1 else dn
        self._dn1 = dn
        if self.trend == -1 and c > self._dn1:
            self.trend = 1
        elif self.trend == 1 and c < self._up1:
            self.trend = -1
        self.up, self.dn = up, dn
        self._prev_c = c
        return self.trend, dn if self.trend == 1 else up


class _NormKama:
    def __init__(self, er_period: int, fast: int, slow: int, norm_period: int) -> None:
        self.er_period = er_period
        self.fast = fast
        self.slow = slow
        self.norm_period = norm_period
        self._ema_fast = _Ema(fast)
        self._closes: deque[float] = deque(maxlen=er_period + 2)
        self.kama_vals: deque[float] = deque(maxlen=norm_period + 2)
        self.value: float | None = None
        self.prev: float | None = None

    def update(self, c: float) -> float | None:
        self._closes.append(c)
        if len(self._closes) < self.er_period + 1:
            return None
        cl = list(self._closes)
        change = abs(c - cl[-self.er_period - 1])
        volatility = sum(abs(cl[i] - cl[i - 1]) for i in range(len(cl) - self.er_period, len(cl)))
        er = min(max(change / max(volatility, 1e-10), 0.0), 1.0)
        sc = er * (2.0 / (self.fast + 1.0) - 2.0 / (self.slow + 1.0)) + 2.0 / (self.slow + 1.0)
        self._ema_fast.update(c)
        if self._ema_fast.v is None:
            return None
        kama = self._ema_fast.v + sc * (c - self._ema_fast.v)
        self.kama_vals.append(kama)
        if len(self.kama_vals) < self.norm_period:
            return None
        ks = list(self.kama_vals)
        lo, hi = min(ks), max(ks)
        rng = max(hi - lo, 1e-10)
        self.prev = self.value
        self.value = (kama - lo) / rng - 0.5
        return self.value

BT_5M = "BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"
BT_10M = "BTCUSDT-PERP.BINANCE-10-MINUTE-LAST-EXTERNAL"
BT_WEEK = "BTCUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL"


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
    raw = [2 * wh - wf]
    for _ in range(sqrt_l - 1):
        raw.append(2 * wh - wf)
    return wma_tail(raw, sqrt_l)


def msk_hour(ts_ns: int) -> int:
    return (utc_hour(ts_ns) + 3) % 24


def utc_weekday(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC"))
    return dt.weekday()


def pivot_high(highs: list[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    i = len(highs) - 1 - right
    window = highs[i - left : i + right + 1]
    v = highs[i]
    if v != max(window):
        return None
    return v


def pivot_low(lows: list[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    i = len(lows) - 1 - right
    window = lows[i - left : i + right + 1]
    v = lows[i]
    if v != min(window):
        return None
    return v


class _LaguerreRsi:
    def __init__(self, gamma: float) -> None:
        self.gamma = gamma
        self.l0 = self.l1 = self.l2 = self.l3 = 0.0

    def update(self, c: float) -> float:
        g = self.gamma
        self.l0 = (1 - g) * c + g * self.l0
        self.l1 = -g * self.l0 + self.l0 + g * self.l1
        self.l2 = -g * self.l1 + self.l1 + g * self.l2
        self.l3 = -g * self.l2 + self.l2 + g * self.l3
        cu = max(self.l0 - self.l1, 0) + max(self.l1 - self.l2, 0) + max(self.l2 - self.l3, 0)
        cd = max(self.l1 - self.l0, 0) + max(self.l2 - self.l1, 0) + max(self.l3 - self.l2, 0)
        return cu / (cu + cd) if (cu + cd) > 0 else 0.5

STRATEGY_SLUG = "tv-sfp-btc-0d7e4"


class SfpBtc0d7e4Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_len: PositiveInt = 5
    rr: PositiveFloat = 2.0
    no_weekend: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 10.0


class SfpBtc0d7e4(Strategy):
    def __init__(self, config: SfpBtc0d7e4Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._opens: list[float] = []
        self._closes: list[float] = []
        self._swing_h: float | None = None
        self._swing_l: float | None = None
        self._bear: dict | None = None
        self._bull: dict | None = None
        self._stop_price: float | None = None
        self._tp_price: float | None = None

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
        if bool(self.config.no_weekend) and utc_weekday(bar.ts_event) >= 5:
            return
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        slen = int(self.config.swing_len)
        ph = pivot_high(self._highs, slen, 1)
        pl = pivot_low(self._lows, slen, 1)
        if ph is not None:
            self._swing_h = ph
        if pl is not None:
            self._swing_l = pl
        if self._stop_price and self._tp_price:
            if self.portfolio.is_net_long(iid) and (l <= self._stop_price or h >= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
            elif self.portfolio.is_net_short(iid) and (h >= self._stop_price or l <= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if self._swing_h is not None and h > self._swing_h and o < self._swing_h and c < self._swing_h:
            oppos = self._swing_h
            for lv in reversed(self._lows[:-1]):
                if lv < oppos:
                    oppos = lv
            self._bear = {"swing": self._swing_h, "oppos": oppos, "wick": h, "active": True}
        if self._bear and self._bear.get("active") and c < self._bear["oppos"]:
            entry = c
            stop = self._bear["wick"]
            risk = stop - entry
            if risk > 0 and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._stop_price = stop
                self._tp_price = entry - risk * float(self.config.rr)
            self._bear["active"] = False
        if self._swing_l is not None and l < self._swing_l and o > self._swing_l and c > self._swing_l:
            oppos = self._swing_l
            for hv in reversed(self._highs[:-1]):
                if hv > oppos:
                    oppos = hv
            self._bull = {"swing": self._swing_l, "oppos": oppos, "wick": l, "active": True}
        if self._bull and self._bull.get("active") and c > self._bull["oppos"]:
            entry = c
            stop = self._bull["wick"]
            risk = entry - stop
            if risk > 0 and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._stop_price = stop
                self._tp_price = entry + risk * float(self.config.rr)
            self._bull["active"] = False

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
