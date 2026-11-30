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


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return math.sqrt(max(var, 0.0))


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


def alma_tail(values: list[float], length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = offset * (length - 1)
    s = length / max(sigma, 1e-12)
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0.0:
        return None
    return total / norm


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


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.line: float | None = None
        self.signal: float | None = None
        self.hist: float | None = None

    def update(self, c: float) -> None:
        self._fast.update(c)
        self._slow.update(c)
        if self._fast.v is None or self._slow.v is None:
            return
        self.line = self._fast.v - self._slow.v
        self._sig.update(self.line)
        self.signal = self._sig.v
        if self.signal is not None:
            self.hist = self.line - self.signal


class _SupertrendTv:
    def __init__(self, mult: float, period: int) -> None:
        self.mult = mult
        self._atr = _Atr(period)
        self.trend = 1
        self.up = self.dn = 0.0
        self._up1 = self._dn1 = 0.0
        self._prev_c: float | None = None

    def update(self, h: float, l: float, c: float) -> int:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None or self._prev_c is None:
            self._prev_c = c
            return 1 if self.trend == 1 else -1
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
        return 1 if self.trend == 1 else -1


class _Dmi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tr = self._pdm = self._mdm = 0.0
        self._seeded = False
        self.di_plus = self.di_minus = 0.0

    def update(self, h: float, l: float, c: float, pc: float) -> None:
        up = h - pc if h > pc else 0.0
        down = pc - l if l < pc else 0.0
        pdm = up if up > down and up > 0 else 0.0
        mdm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if not self._seeded:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            self._seeded = True
            return
        self._tr = self._tr - self._tr / self.length + tr
        self._pdm = self._pdm - self._pdm / self.length + pdm
        self._mdm = self._mdm - self._mdm / self.length + mdm
        if self._tr > 0:
            self.di_plus = 100 * self._pdm / self._tr
            self.di_minus = 100 * self._mdm / self._tr


def hkt_ymd(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Hong_Kong"))
    return dt.year * 10000 + dt.month * 100 + dt.day


def hkt_session_active(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Hong_Kong"))
    hm = dt.hour * 60 + dt.minute
    return (9 * 60 + 15 <= hm < 12 * 60) or (13 * 60 <= hm < 16 * 60)


def hkt_first_30m_window(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Hong_Kong"))
    hm = dt.hour * 60 + dt.minute
    if hm < 9 * 60 + 15:
        return "before"
    if hm < 9 * 60 + 45:
        return "build"
    return "after"
STRATEGY_SLUG = "tv-atc-vot-3174b"


class AtcVot3174bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0


class AtcVot3174b(Strategy):
    def __init__(self, config: AtcVot3174bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._st = _SupertrendTv(3.0, 10)
        self._stc_fast = _Ema(21)
        self._stc_slow = _Ema(50)
        self._gunxo1 = _Ema(56)
        self._gunxo2 = _Ema(56)
        self._dema1 = _Ema(50)
        self._dema2 = _Ema(50)
        self._mm = _Ema(13)
        self._to_fast = _Ema(12)
        self._to_slow = _Ema(24)
        self._dmi = _Dmi(15)
        self._dmi_smooth = _Ema(15)
        self._closes: deque[float] = deque(maxlen=200)
        self._highs: deque[float] = deque(maxlen=200)
        self._lows: deque[float] = deque(maxlen=200)
        self._pc: float | None = None
        self.trend_confirmation = 0
        self.final_trend = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _votes(self, c: float, h: float, l: float) -> tuple[int, int]:
        st_sig = 1 if self._st.update(h, l, c) == 1 else -1
        closes = list(self._closes)
        alma_v = alma_tail(closes, 82, 0.7, 3.8)
        alma_sig = 1 if alma_v is not None and c > alma_v else (-1 if alma_v is not None and c < alma_v else 0)
        cti_len = 45
        cti_sig = 0
        if len(closes) >= cti_len + 1:
            cti_sum = sum(closes[-1 - i] - closes[-1 - cti_len] for i in range(cti_len))
            sd = stdev_tail(closes, cti_len)
            if sd and sd > 0:
                cti = cti_sum / (cti_len * sd)
                cti_sig = 1 if cti > 0.3 else (-1 if cti < -0.3 else 0)
        stc_f = self._stc_fast.update(c)
        stc_s = self._stc_slow.update(c)
        stc_sig = 1 if stc_f and stc_s and stc_f > stc_s else (-1 if stc_f and stc_s and stc_f < stc_s else 0)
        g1 = self._gunxo1.update(c)
        g2 = self._gunxo2.update(c)
        gunxo = 1 if g1 and g2 and c > g1 and c > g2 else (-1 if g1 and g2 and c < g1 and c < g2 else 0)
        e1 = self._dema1.update(c)
        e2 = self._dema2.update(e1) if e1 is not None else None
        dema = (2 * e1 - e2) if e1 is not None and e2 is not None else None
        self._dmi.update(h, l, c, self._pc if self._pc is not None else c)
        dmi_sig = (
            1
            if dema is not None and c > dema and self._dmi.di_plus > self._dmi.di_minus
            else (-1 if dema is not None and c < dema and self._dmi.di_minus > self._dmi.di_plus else 0)
        )
        mm = self._mm.update(c)
        mm_len = 13
        hi = max(list(self._highs)[-mm_len:]) if len(self._highs) >= mm_len else h
        lo = min(list(self._lows)[-mm_len:]) if len(self._lows) >= mm_len else l
        mm_pct = ((c - lo) / max(hi - lo, 1e-12)) * 100.0
        mm_sig = 1 if mm_pct > 70 and mm and c > mm else (-1 if mm_pct < 30 and mm and c < mm else 0)
        ddiff = (self._dmi.di_plus - self._dmi.di_minus) / 100.0
        dsmooth = self._dmi_smooth.update(ddiff)
        dmi_loop = 1 if dsmooth and dsmooth > 0.25 else (-1 if dsmooth and dsmooth < -0.25 else 0)
        to_f = self._to_fast.update(c)
        to_s = self._to_slow.update(c)
        to_sig = 1 if to_f and to_s and to_s != 0 and (to_f - to_s) / to_s > 0 else (-1 if to_f and to_s and to_s != 0 and (to_f - to_s) / to_s < 0 else 0)
        stoch = (c - l) / max(h - l, 1e-12) * 100.0
        stoch_sig = 1 if stoch > 50 and (stoch - 50) / 50 > 0.1 else (-1 if stoch < 50 and (stoch - 50) / 50 < -0.5 else 0)
        bulls = sum(1 for s in (st_sig, alma_sig, cti_sig, stc_sig, gunxo, dmi_sig, mm_sig, dmi_loop, to_sig, stoch_sig) if s == 1)
        bears = sum(1 for s in (st_sig, alma_sig, cti_sig, stc_sig, gunxo, dmi_sig, mm_sig, dmi_loop, to_sig, stoch_sig) if s == -1)
        return bulls, bears

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        bulls, bears = self._votes(c, h, l)
        score_diff = bulls - bears
        raw = 2 if score_diff > 3 else (1 if score_diff > 1 else (-2 if score_diff < -3 else (-1 if score_diff < -1 else 0)))
        if raw > 0:
            self.trend_confirmation = self.trend_confirmation + 1 if self.trend_confirmation >= 0 else 0
        elif raw < 0:
            self.trend_confirmation = self.trend_confirmation - 1 if self.trend_confirmation <= 0 else 0
        confirmed = raw if abs(self.trend_confirmation) >= 2 else 0
        if confirmed != 0:
            self.final_trend = confirmed
        if self.final_trend in (1, 2):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_flat(iid):
                self._open(c, OrderSide.BUY)
        elif self.final_trend in (-1, -2) and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        self._pc = c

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
