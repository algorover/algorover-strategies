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

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


class _AtrRma:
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


class _VolStopBch:
    def __init__(self, atr_len: int, factor: float) -> None:
        self.atr = _AtrRma(atr_len)
        self.factor = factor
        self.max_v = 0.0
        self.min_v = 0.0
        self.uptrend = True
        self.stop = 0.0
        self._seeded = False

    def update(self, src: float, h: float, l: float) -> float | None:
        atr = self.atr.update(h, l, src)
        if atr is None:
            return None
        atr_m = atr * self.factor
        if not self._seeded:
            self.max_v = self.min_v = src
            self.stop = src
            self._seeded = True
            return self.stop
        prev_uptrend = self.uptrend
        self.max_v = max(self.max_v, src)
        self.min_v = min(self.min_v, src)
        if self.uptrend:
            self.stop = max(self.stop, self.max_v - atr_m)
        else:
            self.stop = min(self.stop, self.min_v + atr_m)
        self.uptrend = src - self.stop >= 0.0
        if self.uptrend != prev_uptrend:
            self.max_v = self.min_v = src
            self.stop = self.max_v - atr_m if self.uptrend else self.min_v + atr_m
        return self.stop


class _SupertrendTv:
    def __init__(self, mult: float, period: int) -> None:
        self.mult = mult
        self._atr = _Atr(period)
        self.trend = 1
        self.up = self.dn = 0.0
        self._up1 = self._dn1 = 0.0
        self._prev_c: float | None = None

    def level(self) -> float:
        return self.dn if self.trend == 1 else self.up

    def update(self, h: float, l: float, c: float) -> tuple[int, float]:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None or self._prev_c is None:
            self._prev_c = c
            return self.trend, self.level()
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
        return self.trend, self.level()


class _WilderAdx:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tr = self._pdm = self._mdm = 0.0
        self._dxs: deque[float] = deque(maxlen=length + 2)
        self.adx: float | None = None
        self._ph: float | None = None
        self._pl: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        ph, pl, pc = self._ph, self._pl, self._pc
        self._ph, self._pl, self._pc = h, l, c
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if self._tr == 0.0:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            return None
        self._tr = self._tr - self._tr / self.length + tr
        self._pdm = self._pdm - self._pdm / self.length + pdm
        self._mdm = self._mdm - self._mdm / self.length + mdm
        if self._tr == 0:
            return self.adx
        dip = 100 * self._pdm / self._tr
        dim = 100 * self._mdm / self._tr
        dx = abs(dip - dim) / max(dip + dim, 1e-12) * 100
        self._dxs.append(dx)
        if len(self._dxs) < self.length:
            return None
        self.adx = sum(self._dxs) / len(self._dxs)
        return self.adx


def session_minutes_et(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


class _Wma:
    def __init__(self, n: int) -> None:
        self.n = n
        self._buf: list[float] = []

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.n:
            return None
        if len(self._buf) > self.n:
            self._buf = self._buf[-self.n :]
        weights = list(range(1, self.n + 1))
        return sum(w * v for w, v in zip(weights, self._buf)) / sum(weights)


class _Stoch:
    def __init__(self, k_len: int, smooth_k: int, d_len: int) -> None:
        self.k_len = k_len
        self._ks: deque[float] = deque(maxlen=smooth_k + k_len + 4)
        self._smooth_k = smooth_k
        self._d_len = d_len
        self.k = self.d = None
        self._prev_k = self._prev_d = None

    def update(self, close: float, high: float, low: float) -> tuple[float | None, float | None]:
        self._ks.append(close)
        if len(self._ks) < self.k_len:
            return None, None
        window = list(self._ks)[-self.k_len:]
        lo, hi = min(window), max(window)
        raw_k = 100.0 * (close - lo) / (hi - lo) if hi != lo else 50.0
        if len(self._ks) < self.k_len + self._smooth_k - 1:
            return None, None
        k_vals = [raw_k]
        k_s = sum(k_vals) / len(k_vals)
        self.k = k_s
        if self._prev_k is None:
            self._prev_k = k_s
            return k_s, None
        self._prev_k = k_s
        return k_s, self.d


def wma_series(vals: list[float], n: int) -> float | None:
    if len(vals) < n:
        return None
    window = vals[-n:]
    weights = list(range(1, n + 1))
    return sum(w * v for w, v in zip(weights, window)) / sum(weights)


def stoch_kd(closes: list[float], highs: list[float], lows: list[float], k_len: int, sk: int, d_len: int) -> tuple[float | None, float | None]:
    if len(closes) < k_len + sk:
        return None, None
    raw = []
    for i in range(sk):
        idx = len(closes) - sk + i
        w = closes[idx - k_len + 1 : idx + 1]
        h = highs[idx - k_len + 1 : idx + 1]
        l = lows[idx - k_len + 1 : idx + 1]
        lo, hi = min(l), max(h)
        raw.append(100.0 * (closes[idx] - lo) / (hi - lo) if hi != lo else 50.0)
    k = sum(raw) / len(raw)
    return k, k


def nse_session_active(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Kolkata"))
    hm = dt.hour * 60 + dt.minute
    return 9 * 60 + 15 <= hm < 14 * 60 + 55

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def highest_shifted(highs: list[float], n: int) -> float | None:
    if len(highs) < n + 1:
        return None
    return max(highs[-(n + 1) : -1])


def lowest_shifted(lows: list[float], n: int) -> float | None:
    if len(lows) < n + 1:
        return None
    return min(lows[-(n + 1) : -1])


def highest_tail(vals: list[float], n: int) -> float | None:
    if len(vals) < n:
        return None
    return max(vals[-n:])


def lowest_tail(vals: list[float], n: int) -> float | None:
    if len(vals) < n:
        return None
    return min(vals[-n:])


def utc_hour(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour


def et_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).astimezone(ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def et_date(ts_ns: int):
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).astimezone(ZoneInfo("America/New_York"))
    return dt.date()


def in_hour_range_utc(h: int, start: int, end: int) -> bool:
    if start < end:
        return start <= h < end
    return h >= start or h < end


class _MacdTv:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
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
        self.signal = self._sig.update(self.line)
        return self.line, self.signal


def hma_from_wma(series: list[float], length: int) -> float | None:
    if length < 2 or len(series) < length:
        return None
    half = max(1, length // 2)
    sqrt_n = max(1, round(length**0.5))
    w1 = wma_series(series, half)
    w2 = wma_series(series, length)
    if w1 is None or w2 is None:
        return None
    mid = 2 * w1 - w2
    return wma_series(series[-sqrt_n:] + [mid], sqrt_n)
STRATEGY_SLUG = "tv-omb-pb-8c851"


class OmbPb8c851Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    min_rr: PositiveFloat = 2.0
    atr_sl_pad: PositiveFloat = 0.15
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0


class OmbPb8c851(Strategy):
    def __init__(self, config: OmbPb8c851Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(14)
        self._asia_low = self._asia_high = None
        self._london_low = None
        self._ny_last_low = None
        self._ny_final = None
        self._prev_asia = self._prev_london = self._prev_ny_last = False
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
        hu = utc_hour(bar.ts_event)
        in_asia = in_hour_range_utc(hu, 0, 8)
        in_london = in_hour_range_utc(hu, 7, 16)
        in_ny_last = in_hour_range_utc(hu, 20, 21)
        if in_asia:
            self._asia_low = l if self._asia_low is None else min(self._asia_low, l)
            self._asia_high = h if self._asia_high is None else max(self._asia_high, h)
        if in_london:
            self._london_low = l if self._london_low is None else min(self._london_low, l)
        if in_ny_last:
            self._ny_last_low = l if self._ny_last_low is None else min(self._ny_last_low, l)
        if self._prev_ny_last and not in_ny_last and self._ny_last_low is not None:
            self._ny_final = self._ny_last_low
            self._ny_last_low = None
        asia_end = self._prev_asia and not in_asia
        london_end = self._prev_london and not in_london
        self._prev_asia, self._prev_london, self._prev_ny_last = in_asia, in_london, in_ny_last
        atr = self._atr.update(h, l, c)
        if atr is None or self._ny_final is None:
            return
        if self.portfolio.is_net_long(iid) and self._stop_price is not None and self._tp_price is not None:
            if l <= self._stop_price or h >= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        elif self.portfolio.is_net_short(iid) and self._stop_price is not None and self._tp_price is not None:
            if h >= self._stop_price or l <= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if self.portfolio.is_flat(iid) and asia_end and self._asia_low is not None and self._asia_low < self._ny_final:
            sl = self._asia_high + atr * float(self.config.atr_sl_pad) if self._asia_high else c + atr
            risk = sl - c
            if risk > 0:
                self._stop_price = sl
                self._tp_price = c - risk * float(self.config.min_rr)
                self._open(c, OrderSide.SELL)
        elif (
            self.portfolio.is_flat(iid) and london_end
            and self._asia_low is not None and self._london_low is not None
            and self._asia_low >= self._ny_final and self._london_low >= self._ny_final
        ):
            sl = self._ny_final - atr * float(self.config.atr_sl_pad)
            risk = c - sl
            if risk > 0:
                self._stop_price = sl
                self._tp_price = c + risk * float(self.config.min_rr)
                self._open(c, OrderSide.BUY)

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
