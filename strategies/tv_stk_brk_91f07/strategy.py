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
from datetime import datetime, timedelta
from math import atan, degrees, sqrt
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
    den = length * (length + 1) / 2.0
    return sum(w * j for j, w in enumerate(window, 1)) / den


class _Hull:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._raws: deque[float] = deque(maxlen=max(4, int(round(sqrt(length))) + 2))
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        self._closes.append(c)
        length = self.length
        if len(self._closes) < length:
            return None
        half = max(1, length // 2)
        series = list(self._closes)
        w1 = series[-half:]
        w2 = series[-length:]
        wm1 = sum(w * j for j, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
        wm2 = sum(w * j for j, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
        raw = 2.0 * wm1 - wm2
        self._raws.append(raw)
        sq = max(1, int(round(sqrt(length))))
        if len(self._raws) < sq:
            return None
        hw = list(self._raws)[-sq:]
        self.value = sum(w * j for j, w in enumerate(hw, 1)) / (sq * (sq + 1) / 2)
        return self.value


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


class _Wma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.n:
            return None
        window = list(self.buf)
        return sum(w * j for j, w in enumerate(window, 1)) / (self.n * (self.n + 1) / 2)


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


def session_minutes_utc(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC"))
    return dt.hour * 60 + dt.minute


def ny_day_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.strftime("%Y-%m-%d")


def vn_session_active(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Ho_Chi_Minh"))
    hm = dt.hour * 60 + dt.minute
    return 9 * 60 <= hm < 14 * 60 + 30


def update_ha(o: float, h: float, l: float, c: float, prev: tuple[float, float, float, float] | None):
    ha_c = (o + h + l + c) / 4.0
    ha_o = (prev[0] + prev[3]) / 2.0 if prev else (o + c) / 2.0
    ha_h = max(h, ha_o, ha_c)
    ha_l = min(l, ha_o, ha_c)
    return ha_o, ha_h, ha_l, ha_c


class _Macd:
    def __init__(self) -> None:
        self._e12 = _Ema(12)
        self._e26 = _Ema(26)
        self._sig = _Ema(9)
        self.line = self.signal = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        e12 = self._e12.update(c)
        e26 = self._e26.update(c)
        if e12 is None or e26 is None:
            return None, None
        self.line = e12 - e26
        sig = self._sig.update(self.line)
        if sig is None:
            return self.line, None
        self.signal = sig
        return self.line, sig


import math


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


class _Bb:
    def __init__(self, length: int, mult: float) -> None:
        self.length = length
        self.mult = mult
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, c: float) -> tuple[float | None, float | None, float | None]:
        self._buf.append(c)
        if len(self._buf) < self.length:
            return None, None, None
        vals = list(self._buf)
        basis = sum(vals) / len(vals)
        var = sum((x - basis) ** 2 for x in vals) / len(vals)
        dev = sqrt(var) * self.mult
        return basis, basis + dev, basis - dev


def tail_max(values: deque[float], n: int, skip_last: int = 0) -> float | None:
    if len(values) < n + skip_last:
        return None
    arr = list(values)
    if skip_last:
        arr = arr[: -skip_last]
    return max(arr[-n:])


def tail_min(values: deque[float], n: int, skip_last: int = 0) -> float | None:
    if len(values) < n + skip_last:
        return None
    arr = list(values)
    if skip_last:
        arr = arr[: -skip_last]
    return min(arr[-n:])


class _Psar:
    def __init__(self, af0: float, af_step: float, af_max: float) -> None:
        self.af0, self.af_step, self.af_max = af0, af_step, af_max
        self.value: float | None = None
        self._af = af0
        self._ep: float | None = None
        self._trend = 1
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self.value is None:
            self.value = l
            self._ep = h
            self._pc = c
            return None
        prev = self.value
        if self._trend == 1:
            self.value = min(prev, l)
            if h > (self._ep or h):
                self._ep = h
                self._af = min(self._af + self.af_step, self.af_max)
        else:
            self.value = max(prev, h)
            if l < (self._ep or l):
                self._ep = l
                self._af = min(self._af + self.af_step, self.af_max)
        if self._trend == 1 and l < prev:
            self._trend = -1
            self.value = self._ep or h
            self._ep = l
            self._af = self.af0
        elif self._trend == -1 and h > prev:
            self._trend = 1
            self.value = self._ep or l
            self._ep = h
            self._af = self.af0
        self._pc = c
        return self.value


class _HmaLite:
    def __init__(self, length: int, lookback: int) -> None:
        self.length = length
        self.lookback = lookback
        self._hull = _Hull(length)
        self._hist: deque[float] = deque(maxlen=lookback + 3)
        self.line: float | None = None
        self.next_band: float | None = None
        self.curve: int = 0

    def update(self, src: float) -> None:
        h = self._hull.update(src)
        if h is None:
            return
        self._hist.append(h)
        if len(self._hist) < self.lookback + 2:
            self.line = h
            return
        hh = list(self._hist)
        d = hh[-2] - hh[-(self.lookback + 2)]
        dp = d / max(self.lookback, 1)
        nb = hh[-2] + dp
        self.line = hh[-1]
        self.next_band = nb
        self.curve = 1 if self.line > nb else -1


class _Adx:
    def __init__(self, di_len: int, adx_len: int) -> None:
        self._tr = _Rma(di_len)
        self._pdm = _Rma(di_len)
        self._mdm = _Rma(di_len)
        self._adx = _Rma(adx_len)
        self._pc: tuple[float, float, float] | None = None
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = (h, l, c)
            return None
        ph, pl, pc = self._pc
        self._pc = (h, l, c)
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_v = self._tr.update(tr)
        pdm_v = self._pdm.update(pdm)
        mdm_v = self._mdm.update(mdm)
        if tr_v is None or pdm_v is None or mdm_v is None or tr_v == 0:
            return self.adx
        dip = 100.0 * pdm_v / tr_v
        dim = 100.0 * mdm_v / tr_v
        dx = abs(dip - dim) / max(dip + dim, 1e-12) * 100.0
        self.adx = self._adx.update(dx)
        return self.adx


def pivot_high_tail(highs: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(highs) < need:
        return None
    mid = highs[-(right + 1)]
    return mid if mid == max(highs[-need:]) else None


def pivot_low_tail(lows: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(lows) < need:
        return None
    mid = lows[-(right + 1)]
    return mid if mid == min(lows[-need:]) else None


def dema_pair(fast: _Ema, slow: _Ema, src_ema: _Ema, c: float) -> tuple[float | None, float | None]:
    e1 = src_ema.update(c)
    if e1 is None:
        return None, None
    e2 = fast.update(e1)
    e3 = slow.update(e1)
    if e2 is None or e3 is None:
        return None, None
    return 2.0 * e2 - e1, 2.0 * e3 - e1

STRATEGY_SLUG = "tv-stk-brk-91f07"

class StkBrk91f07Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    breakout_len: PositiveInt = 20
    bars_in_trade: PositiveInt = 20
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 2.0
    tp_atr_mult: PositiveFloat = 3.0
    use_profit_target: bool = True
    use_trend_filter: bool = True
    trend_len: PositiveInt = 50
    use_volume_filter: bool = True
    vol_len: PositiveInt = 20
    vol_mult: PositiveFloat = 1.2
    allow_short: bool = True
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_total_exposure_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0


class StkBrk91f07(Strategy):
    def __init__(self, config: StkBrk91f07Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=int(config.breakout_len) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.breakout_len) + 2)
        self._closes: deque[float] = deque(maxlen=max(250, int(config.trend_len) + 5))
        self._vols: deque[float] = deque(maxlen=int(config.vol_len) + 2)
        self._atr = _Atr(int(config.atr_len))
        self._entry_bar = 0
        self._bar_i = 0
        self._long_sl = self._long_tp = self._short_sl = self._short_tp = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = float(bar.volume.as_double()) if bar.volume else 0.0
        self._bar_i += 1
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        self._vols.append(vol)
        atr = self._atr.update(h, l, c)
        if atr is None or len(self._highs) < int(self.config.breakout_len) + 1:
            return
        prev_hi = tail_max(self._highs, int(self.config.breakout_len), skip_last=1)
        prev_lo = tail_min(self._lows, int(self.config.breakout_len), skip_last=1)
        if prev_hi is None or prev_lo is None:
            return
        trend = sma_tail(list(self._closes), int(self.config.trend_len))
        vol_avg = sma_tail(list(self._vols), int(self.config.vol_len)) if bool(self.config.use_volume_filter) else None
        trend_ok_l = not bool(self.config.use_trend_filter) or (trend is not None and c > trend)
        trend_ok_s = not bool(self.config.use_trend_filter) or (trend is not None and c < trend)
        vol_ok = not bool(self.config.use_volume_filter) or (vol_avg is not None and vol >= vol_avg * float(self.config.vol_mult))
        long_brk = c > prev_hi and trend_ok_l and vol_ok
        short_brk = bool(self.config.allow_short) and c < prev_lo and trend_ok_s and vol_ok
        if self.portfolio.is_flat(iid) and long_brk:
            self._long_sl = o - atr * float(self.config.atr_mult)
            self._long_tp = o + atr * float(self.config.tp_atr_mult) if bool(self.config.use_profit_target) else None
            self._open(o, OrderSide.BUY)
            self._entry_bar = self._bar_i
        elif self.portfolio.is_flat(iid) and short_brk:
            self._short_sl = o + atr * float(self.config.atr_mult)
            self._short_tp = o - atr * float(self.config.tp_atr_mult) if bool(self.config.use_profit_target) else None
            self._open(o, OrderSide.SELL)
            self._entry_bar = self._bar_i
        if self.portfolio.is_net_long(iid):
            self._long_sl = max(self._long_sl or o, c - atr * float(self.config.atr_mult))
            if self._bar_i - self._entry_bar >= int(self.config.bars_in_trade):
                self.close_all_positions(iid, reduce_only=True)
            elif self._long_sl and (l <= self._long_sl or (self._long_tp and h >= self._long_tp)):
                self.close_all_positions(iid, reduce_only=True)
        elif self.portfolio.is_net_short(iid):
            self._short_sl = min(self._short_sl or o, c + atr * float(self.config.atr_mult))
            if self._bar_i - self._entry_bar >= int(self.config.bars_in_trade):
                self.close_all_positions(iid, reduce_only=True)
            elif self._short_sl and (h >= self._short_sl or (self._short_tp and l <= self._short_tp)):
                self.close_all_positions(iid, reduce_only=True)
        else:
            self._long_sl = self._long_tp = self._short_sl = self._short_tp = None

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
