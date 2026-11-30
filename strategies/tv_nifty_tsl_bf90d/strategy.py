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


def linreg_end(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    y = values[-length:]
    n = len(y)
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    num = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return y_mean
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


def stoch_pair(highs: list[float], lows: list[float], closes: list[float], length: int, k_smooth: int, d_smooth: int):
    if len(closes) < length:
        return None, None
    raw = []
    for i in range(length - 1, len(closes)):
        hh = max(highs[i - length + 1 : i + 1])
        ll = min(lows[i - length + 1 : i + 1])
        raw.append(50.0 if hh == ll else 100.0 * (closes[i] - ll) / (hh - ll))
    if len(raw) < k_smooth:
        return None, None
    vf = sum(raw[-k_smooth:]) / k_smooth
    slow = [sum(raw[i - k_smooth + 1 : i + 1]) / k_smooth for i in range(k_smooth - 1, len(raw))]
    if len(slow) < d_smooth:
        return vf, None
    vs = sum(slow[-d_smooth:]) / d_smooth
    return vf, vs


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.line: float | None = None
        self.signal: float | None = None
        self.prev_line: float | None = None
        self.prev_signal: float | None = None

    def update(self, c: float):
        self._fast.update(c)
        self._slow.update(c)
        if self._fast.v is None or self._slow.v is None:
            return None, None
        self.prev_line, self.prev_signal = self.line, self.signal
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
        tr_v, pdm_v, mdm_v = self._tr.update(tr), self._pdm.update(pdm), self._mdm.update(mdm)
        if None in (tr_v, pdm_v, mdm_v) or tr_v == 0:
            return self.adx
        dx = abs(100 * pdm_v / tr_v - 100 * mdm_v / tr_v) / max(100 * pdm_v / tr_v + 100 * mdm_v / tr_v, 1e-12) * 100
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


class _VwapDay:
    def __init__(self) -> None:
        self._day: int | None = None
        self._pv = self._vol = 0.0
        self.value: float | None = None

    def step(self, day_key: int, typical: float, vol: float) -> float | None:
        if self._day != day_key:
            self._day = day_key
            self._pv = self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


def percent_rank(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = values[-length:]
    return 100.0 * sum(1 for x in w if x < w[-1]) / length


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
    elif not strat.portfolio.is_flat(iid):
        strat.close_all_positions(iid, reduce_only=True)
STRATEGY_SLUG = "tv-nifty-tsl-bf90d"


class NiftyTslBf90dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    adx_entry: PositiveFloat = 25.0
    adx_exit: PositiveFloat = 20.0
    st_len: PositiveInt = 10
    st_mult: PositiveFloat = 3.0
    atr_len: PositiveInt = 14
    atr_trail: PositiveFloat = 1.5
    vol_spike: PositiveFloat = 1.5
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class NiftyTslBf90d(Strategy):
    def __init__(self, config: NiftyTslBf90dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: list[float] = []
        self._vols: deque[float] = deque(maxlen=20)
        self._macd = _Macd(12, 26, 9)
        self._adx = _Adx(17, 14)
        self._st = _SupertrendTv(float(config.st_mult), int(config.st_len))
        self._atr = _Atr(int(config.atr_len))
        self._prev_c: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = bar.volume.as_double()
        self._closes.append(c)
        self._vols.append(vol)
        mid = sma_tail(self._closes, int(self.config.bb_len))
        sd = stdev_tail(self._closes, int(self.config.bb_len))
        if mid is None or sd is None:
            return
        upper, lower = mid + float(self.config.bb_mult) * sd, mid - float(self.config.bb_mult) * sd
        macd_line, sig = self._macd.update(c)
        adx = self._adx.update(h, l, c)
        atr = self._atr.update(h, l, c)
        st_dir, st_val = self._st.update(h, l, c)
        vma = sma_tail(self._vols, 20)
        pc = self._prev_c
        long_en = (
            pc is not None
            and crossed_over(pc, self._prev_upper or upper, c, upper)
            and adx is not None
            and adx > float(self.config.adx_entry)
            and vma is not None
            and vol > vma * float(self.config.vol_spike)
            and c > st_val
        )
        short_en = (
            pc is not None
            and crossed_under(pc, self._prev_lower or lower, c, lower)
            and adx is not None
            and adx > float(self.config.adx_entry)
            and vma is not None
            and vol > vma * float(self.config.vol_spike)
            and c < st_val
        )
        if long_en:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        if short_en:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
        if macd_line is not None and sig is not None and atr is not None and pc is not None:
            trail_long = c - atr * float(self.config.atr_trail)
            trail_short = c + atr * float(self.config.atr_trail)
            pl, ps = self._macd.prev_line, self._macd.prev_signal
            macd_x_dn = pl is not None and ps is not None and crossed_under(pl, ps, macd_line, sig)
            macd_x_up = pl is not None and ps is not None and crossed_over(pl, ps, macd_line, sig)
            long_x = macd_x_dn or c < trail_long or (adx is not None and adx < float(self.config.adx_exit))
            short_x = macd_x_up or c > trail_short or (adx is not None and adx < float(self.config.adx_exit))
            if self.portfolio.is_net_long(iid) and long_x:
                self.close_all_positions(iid, reduce_only=True)
            if self.portfolio.is_net_short(iid) and short_x:
                self.close_all_positions(iid, reduce_only=True)
        self._prev_c = c
        self._prev_upper, self._prev_lower = upper, lower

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
