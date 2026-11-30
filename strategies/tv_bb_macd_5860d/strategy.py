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


def sma_tail(values, length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)
    return sum(seq[-length:]) / length


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def combo_flip(iid, strat, pos: int, c: float, reverse: bool) -> None:
    if reverse:
        pos = {-1: 1, 1: -1}.get(pos, pos)
    if pos == 1:
        if strat.portfolio.is_net_short(iid):
            strat.close_all_positions(iid, reduce_only=True)
        if strat.portfolio.is_flat(iid):
            strat._open(c, OrderSide.BUY)
    elif pos == -1:
        if strat.portfolio.is_net_long(iid):
            strat.close_all_positions(iid, reduce_only=True)
        if strat.portfolio.is_flat(iid):
            strat._open(c, OrderSide.SELL)


def wma_list(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def hma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_p = max(1, round(math.sqrt(length)))
    raw: list[float] = []
    for end in range(length, len(values) + 1):
        seg = values[:end]
        wh = wma_list(seg, half)
        wf = wma_list(seg, length)
        if wh is None or wf is None:
            continue
        raw.append(2.0 * wh - wf)
    return wma_list(raw, sqrt_p) if len(raw) >= sqrt_p else None


def jerusalem_minute(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Jerusalem"))
    return dt.hour * 60 + dt.minute


def pivot_high_tail(highs: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(highs) < need:
        return None
    mid = highs[-(right + 1)]
    window = highs[-need:]
    if mid != max(window):
        return None
    return mid



class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.line: float | None = None
        self.signal: float | None = None
        self.prev_hist: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None, float | None]:
        self._fast.update(c)
        self._slow.update(c)
        if self._fast.v is None or self._slow.v is None:
            return None, None, None
        self.line = self._fast.v - self._slow.v
        self._sig.update(self.line)
        sig = self._sig.v
        hist = (self.line - sig) if sig is not None else None
        out = (self.line, sig, hist)
        if hist is not None:
            self.prev_hist = hist
        return out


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


class _Adx:
    def __init__(self, di_len: int, adx_len: int) -> None:
        self._tr = _Rma(di_len)
        self._pdm = _Rma(di_len)
        self._mdm = _Rma(di_len)
        self._adx = _Rma(adx_len)
        self._pc: tuple[float, float, float] | None = None
        self.adx: float | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None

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
        tr_v, pdm_v, mdm_v = self._tr.update(tr), self._pdm.update(pdm), self._mdm.update(mdm)
        if None in (tr_v, pdm_v, mdm_v) or tr_v == 0:
            return self.adx
        self.plus_di = 100 * pdm_v / tr_v
        self.minus_di = 100 * mdm_v / tr_v
        den = self.plus_di + self.minus_di
        dx = abs(self.plus_di - self.minus_di) / den * 100 if den else 0.0
        self.adx = self._adx.update(dx)
        return self.adx


class _Vwma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._pv: deque[float] = deque(maxlen=length)
        self._vol: deque[float] = deque(maxlen=length)

    def update(self, price: float, vol: float) -> float | None:
        v = max(vol, 1e-12)
        self._pv.append(price * v)
        self._vol.append(v)
        if len(self._vol) < self.length:
            return None
        sv = sum(self._vol)
        return sum(self._pv) / sv if sv else None


def utc_hm(ts_ns: int) -> tuple[int, int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.isoweekday(), dt.hour, dt.minute


def rising_tail(values: list[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    w = values[-n:]
    return all(w[i] > w[i - 1] for i in range(1, len(w)))


def frama_step(highs: list[float], lows: list[float], price: float, length: int, fc: int, sc: int, prev_out: float | None, prev_dimen: float | None):
    import math

    len1 = length // 2
    if len(highs) < length or len(lows) < length:
        return prev_out, prev_dimen
    h1, l1 = max(highs[-len1:]), min(lows[-len1:])
    h2, l2 = max(highs[-length:][-len1:]), min(lows[-length:][-len1:])
    h3, l3 = max(highs[-length:]), min(lows[-length:])
    n1, n2, n3 = (h1 - l1) / len1, (h2 - l2) / len1, (h3 - l3) / length
    dimen1 = (math.log(n1 + n2) - math.log(n3)) / math.log(2) if n1 > 0 and n2 > 0 and n3 > 0 else (prev_dimen or 1.5)
    dimen = dimen1 if n1 > 0 and n2 > 0 and n3 > 0 else (prev_dimen or dimen1)
    w = math.log(2 / (sc + 1))
    alpha1 = math.exp(w * (dimen - 1))
    oldalpha = min(1.0, max(0.01, alpha1))
    old_n = (2 - oldalpha) / oldalpha
    n_ = (((sc - fc) * (old_n - 1)) / (sc - 1)) + fc
    alpha_ = 2 / (n_ + 1)
    alpha = min(1.0, max(2 / (sc + 1), alpha_))
    out = price if prev_out is None else (1 - alpha) * prev_out + alpha * price
    return out, dimen


class _TsiSmio:
    def __init__(self, short: int, long: int, sig: int) -> None:
        self._pc: float | None = None
        self._pc_hist: list[float] = []
        self.short, self.long, self.sig = short, long, sig
        self._sig = _Ema(sig)
        self.erg: float | None = None
        self.sig_v: float | None = None
        self.prev_osc: float | None = None
        self.osc: float | None = None

    def _double_smooth(self, src: list[float]) -> float | None:
        if len(src) < self.long:
            return None
        ema1: float | None = None
        ema2: float | None = None
        for x in src[-self.long :]:
            if ema1 is None:
                ema1 = x
            else:
                a1 = 2.0 / (self.short + 1)
                ema1 = a1 * x + (1 - a1) * ema1
        tail = []
        for x in src[-self.long :]:
            if ema1 is None:
                continue
            a1 = 2.0 / (self.short + 1)
            tail.append(a1 * x + (1 - a1) * (tail[-1] if tail else ema1))
        if len(tail) < self.long:
            return None
        ema2 = tail[0]
        for x in tail[1:]:
            a2 = 2.0 / (self.long + 1)
            ema2 = a2 * x + (1 - a2) * ema2
        return ema2

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        self._pc_hist.append(c - self._pc)
        self._pc = c
        num = self._double_smooth(self._pc_hist)
        den = self._double_smooth([abs(x) for x in self._pc_hist])
        if num is None or den is None or den == 0:
            return None
        self.erg = 100.0 * num / den
        self._sig.update(self.erg)
        self.sig_v = self._sig.v
        if self.sig_v is None:
            return None
        self.prev_osc = self.osc
        self.osc = self.erg - self.sig_v
        return self.osc


def pivot_low_tail(lows: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(lows) < need:
        return None
    mid = lows[-(right + 1)]
    window = lows[-need:]
    if mid != min(window):
        return None
    return mid

from zoneinfo import ZoneInfo


def bangkok_flags(ts_ns: int) -> tuple[bool, bool]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Bangkok"))
    hm = dt.hour * 60 + dt.minute
    in_asian = 5 * 60 <= hm < 13 * 60
    in_trade = hm >= 13 * 60 or hm < 4 * 60
    return in_asian, in_trade


def utc_hour(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).hour


class _Vwma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._pv: deque[float] = deque(maxlen=length)
        self._vol: deque[float] = deque(maxlen=length)

    def update(self, price: float, vol: float) -> float | None:
        v = max(vol, 1.0)
        self._pv.append(price * v)
        self._vol.append(v)
        if len(self._vol) < self.length:
            return None
        sv = sum(self._vol)
        return sum(self._pv) / sv if sv else None


class _Adx:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tr = _Rma(n)
        self._pdm = _Rma(n)
        self._mdm = _Rma(n)
        self._dx = _Rma(n)
        self._ph = self._pl = self._pc = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        up = h - self._ph
        dn = self._pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        self._ph, self._pl, self._pc = h, l, c
        trv = self._tr.update(tr)
        pdv = self._pdm.update(pdm)
        mdv = self._mdm.update(mdm)
        if trv is None or pdv is None or mdv is None or trv == 0:
            return None
        pdi = 100.0 * pdv / trv
        mdi = 100.0 * mdv / trv
        den = pdi + mdi
        if den == 0:
            return None
        dx = 100.0 * abs(pdi - mdi) / den
        return self._dx.update(dx)


def linreg_slope(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    x = list(range(length))
    n = length
    sx, sy = sum(x), sum(y)
    sxx = sum(i * i for i in x)
    sxy = sum(i * j for i, j in zip(x, y, strict=True))
    den = n * sxx - sx * sx
    if den == 0:
        return None
    return (n * sxy - sx * sy) / den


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
STRATEGY_SLUG = "tv-bb-macd-5860d"


class BbMacd5860dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    macd_fast: PositiveInt = 6
    macd_slow: PositiveInt = 12
    macd_sig: PositiveInt = 8
    atr_mult: PositiveFloat = 0.5
    use_vol: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class BbMacd5860d(Strategy):
    def __init__(self, config: BbMacd5860dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: list[float] = []
        self._vols: deque[float] = deque(maxlen=20)
        self._hists: deque[float] = deque(maxlen=4)
        self._highs: list[float] = []
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_sig))
        self._atr = _Atr(14)
        self._prev_close: float | None = None
        self._prev_basis: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = float(bar.volume)
        self._closes.append(c)
        self._highs.append(h)
        self._vols.append(vol)
        basis = sma_tail(self._closes, int(self.config.bb_len))
        dev = stdev_tail(self._closes, int(self.config.bb_len))
        if basis is None or dev is None:
            return
        upper = basis + float(self.config.bb_mult) * dev
        line, sig, hist = self._macd.update(c)
        atr_v = self._atr.update(h, l, c)
        if hist is not None:
            self._hists.append(hist)
        vol_avg = sma_tail(self._vols, 20)
        vol_ok = (not self.config.use_vol) or (vol_avg is not None and vol >= vol_avg)
        prev_c, prev_b = self._prev_close, self._prev_basis
        mom = line is not None and sig is not None and hist is not None and line > sig and hist > 0
        hist_grow = len(self._hists) >= 2 and self._hists[-1] > self._hists[-2]
        price_br = prev_c is not None and prev_b is not None and prev_c <= prev_b and c > basis and mom and hist_grow
        macd_br = prev_c is not None and line is not None and sig is not None and hist is not None and crossed_over(0, 0, line, sig) and c > basis and hist > 0
        entry = (price_br or macd_br) and vol_ok and c > o
        near_upper = len(self._highs) >= 3 and max(self._highs[-3:]) >= upper
        bleed = len(self._hists) >= 3 and self._hists[-1] < self._hists[-2] < self._hists[-3]
        stall = c < o and prev_c is not None and c <= prev_c
        exit_dist = near_upper and bleed and stall
        exit_trend = atr_v is not None and c < (basis - atr_v * float(self.config.atr_mult)) and c < o
        exit_exh = c > upper and line is not None and sig is not None and line > 0 and line > sig * 2.5
        if entry and self.portfolio.is_flat(iid):
            self._open(c, OrderSide.BUY)
        if (exit_dist or exit_trend or exit_exh) and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        self._prev_close, self._prev_basis = c, basis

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
