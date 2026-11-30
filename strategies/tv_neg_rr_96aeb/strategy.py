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


class _MomStack:
    def __init__(self) -> None:
        self._mom = deque(maxlen=220)
        self._e9 = _Ema(9)
        self._e21 = _Ema(21)
        self._e55 = _Ema(55)
        self.basis1 = self.basis5 = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        m = c - (self._mom[-1] if self._mom else c)
        self._mom.append(c)
        self._e9.update(m)
        self._e21.update(m)
        self._e55.update(m)
        m9 = self._e9.v
        m21 = self._e21.v
        m55 = self._e55.v
        if m9 is None or m21 is None or m55 is None:
            return None, None
        self.basis1 = (m9 + m21) / 2.0
        self.basis5 = (m21 + m55) / 2.0
        return self.basis1, self.basis5


class _ScpCore:
    def __init__(self) -> None:
        self._rsi = _Rsi(14)
        self._atr10 = _Atr(10)
        self._atr14 = _Atr(14)
        self._hull = _Hull(20)
        self._adx = _WilderAdx(14)
        self._e9 = _Ema(9)
        self._e21 = _Ema(21)
        self._e50 = _Ema(50)
        self._vol_sma = _Sma(45)
        self._stack = _MomStack()
        self._macd = _Macd()
        self._closes: deque[float] = deque(maxlen=120)
        self._highs: deque[float] = deque(maxlen=120)
        self._lows: deque[float] = deque(maxlen=120)
        self._volumes: deque[float] = deque(maxlen=120)
        self._hull_hist: deque[float] = deque(maxlen=8)
        self.st_dir = 1
        self.market_structure = 0
        self._last_hh = self._last_ll = None
        self._prev_h = self._prev_l = None

    def _supertrend_dir(self, h: float, l: float, c: float, atr: float) -> int:
        src = (h + l) / 2.0
        upper = src + 3.0 * atr
        lower = src - 3.0 * atr
        if c > upper:
            self.st_dir = -1
        elif c < lower:
            self.st_dir = 1
        return self.st_dir

    def update(self, o: float, h: float, l: float, c: float, vol: float) -> dict:
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._volumes.append(vol)
        rsi = self._rsi.update(c)
        atr10 = self._atr10.update(h, l, c)
        atr14 = self._atr14.update(h, l, c)
        hull = self._hull.update(c)
        adx = self._adx.update(h, l, c)
        e9, e21, e50 = self._e9.update(c), self._e21.update(c), self._e50.update(c)
        vavg = self._vol_sma.update(vol)
        b1, b5 = self._stack.update(c)
        ml, _ = self._macd.update(c)
        out = {"ready": False, "atr14": atr14}
        if atr14 is None or hull is None or adx is None or e9 is None or e21 is None or e50 is None or rsi is None:
            self._prev_h, self._prev_l = h, l
            return out
        st = self._supertrend_dir(h, l, c, atr10 or atr14)
        if hull is not None:
            self._hull_hist.append(hull)
        hull_rise = len(self._hull_hist) >= 4 and self._hull_hist[-1] > self._hull_hist[-3]
        hull_fall = len(self._hull_hist) >= 4 and self._hull_hist[-1] < self._hull_hist[-3]
        bull_align = e9 > e21 > e50
        bear_align = e9 < e21 < e50
        trend_bull = hull_rise and st == -1 and (adx or 0) > 20 and bull_align
        trend_bear = hull_fall and st == 1 and (adx or 0) > 20 and bear_align
        mom_bull = ml is not None and ml > 0
        mom_bear = ml is not None and ml < 0
        bull_fvg = len(self._lows) >= 3 and self._lows[-1] > self._highs[-3]
        bear_fvg = len(self._highs) >= 3 and self._highs[-1] < self._lows[-3]
        if self._prev_h is not None and h > self._prev_h:
            self._last_hh = h if self._last_hh is None else max(self._last_hh, h)
            self.market_structure = 1
        if self._prev_l is not None and l < self._prev_l:
            self._last_ll = l if self._last_ll is None else min(self._last_ll, l)
            self.market_structure = -1
        hh50 = max(list(self._highs)[-50:]) if len(self._highs) >= 50 else h
        ll50 = min(list(self._lows)[-50:]) if len(self._lows) >= 50 else l
        eq = (hh50 + ll50) / 2.0
        struct_bull = (bull_fvg or False) and self.market_structure == 1 and c < eq
        struct_bear = (bear_fvg or False) and self.market_structure == -1 and c > eq
        spread = (b1 - b5) if b1 is not None and b5 is not None else 0.0
        wave_bull = spread > 5
        wave_bear = spread < -5
        vol_surge = vavg is not None and vol > vavg * 2.25
        liq_bull = vol_surge and self._prev_l is not None and l < self._prev_l
        liq_bear = vol_surge and self._prev_h is not None and h > self._prev_h
        div_bull = rsi < 35 and c > (self._closes[-5] if len(self._closes) >= 5 else c)
        div_bear = rsi > 65 and c < (self._closes[-5] if len(self._closes) >= 5 else c)
        inst_bull = rsi > 52 and mom_bull
        inst_bear = rsi < 48 and mom_bear
        bull = sum([trend_bull, mom_bull, struct_bull, wave_bull, liq_bull, div_bull, inst_bull])
        bear = sum([trend_bear, mom_bear, struct_bear, wave_bear, liq_bear, div_bear, inst_bear])
        out.update({
            "ready": True,
            "atr14": atr14,
            "bull": bull,
            "bear": bear,
            "trend_bull": trend_bull,
            "trend_bear": trend_bear,
        })
        self._prev_h, self._prev_l = h, l
        return out
STRATEGY_SLUG = "tv-neg-rr-96aeb"


class NegRr96aebConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    risk_amount: PositiveFloat = 1000.0
    reward_amount: PositiveFloat = 300.0
    atr_len: PositiveInt = 14
    wick_ratio: PositiveFloat = 2.0
    min_body_atr: PositiveFloat = 0.1
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class NegRr96aeb(Strategy):
    def __init__(self, config: NegRr96aebConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(int(config.atr_len))
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=4)
        self._entry_px: float | None = None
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
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._bars.append((o, h, l, c))
        atr = self._atr.update(h, l, c)
        if len(self._bars) < 2 or atr is None:
            return
        po, ph, pl, pc = self._bars[-2]
        prev_atr = atr
        pmax = max(po, pc)
        pmin = min(po, pc)
        body = pmax - pmin
        upper_w = ph - pmax
        lower_w = pmin - pl
        total_w = upper_w + lower_w
        wr = float(self.config.wick_ratio)
        mb = float(self.config.min_body_atr)
        wick_ok = total_w > prev_atr
        upper_dom = upper_w > lower_w * wr
        lower_dom = lower_w > upper_w * wr
        not_doji = body >= prev_atr * mb
        flat = self.portfolio.is_flat(iid)
        long_sig = flat and wick_ok and upper_dom and not_doji
        short_sig = flat and wick_ok and lower_dom and not_doji
        risk = float(self.config.risk_amount)
        reward = float(self.config.reward_amount)
        if long_sig:
            self._entry_px = c
            self._stop_price = c - risk
            self._limit_price = c + reward
            self._open(c, OrderSide.BUY)
        if short_sig:
            self._entry_px = c
            self._stop_price = c + risk
            self._limit_price = c - reward
            self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and self._stop_price is not None and self._limit_price is not None:
            if l <= self._stop_price or h >= self._limit_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = self._entry_px = None
        if self.portfolio.is_net_short(iid) and self._stop_price is not None and self._limit_price is not None:
            if h >= self._stop_price or l <= self._limit_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = self._entry_px = None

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
