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
from math import sqrt
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def bangkok_flags(ts_ns: int) -> tuple[bool, bool, bool]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Bangkok"))
    hm = dt.hour * 60 + dt.minute
    in_asian = 5 * 60 <= hm < 13 * 60
    in_trade = hm >= 13 * 60 or hm < 4 * 60
    trade_end = hm >= 4 * 60 and hm < 5 * 60
    return in_asian, in_trade, trade_end


def utc_hour(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC")).hour


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self.prev: float | None = None

    def update(self, x: float) -> float | None:
        self.prev = self.v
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


class _SuperTrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._atr = _AtrRma(atr_len)
        self._factor = factor
        self._upper: float | None = None
        self._lower: float | None = None
        self.dir = 1

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int]:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None, self.dir
        hl2 = (h + l) / 2.0
        up = hl2 + self._factor * atr
        dn = hl2 - self._factor * atr
        if self._upper is None:
            self._upper, self._lower = up, dn
        else:
            self._upper = min(up, self._upper) if c < self._upper else up
            self._lower = max(dn, self._lower) if c > self._lower else dn
        if self.dir == -1 and c > self._upper:
            self.dir = 1
        elif self.dir == 1 and c < self._lower:
            self.dir = -1
        stop = self._lower if self.dir == 1 else self._upper
        return stop, self.dir


class _Macd:
    def __init__(self) -> None:
        self._e12 = _Ema(12)
        self._e26 = _Ema(26)
        self._sig = _Ema(9)
        self.line = self.signal = None
        self.hist = None
        self._hist_prev: float | None = None

    def update(self, c: float) -> None:
        e12 = self._e12.update(c)
        e26 = self._e26.update(c)
        if e12 is None or e26 is None:
            return
        self.line = e12 - e26
        sig = self._sig.update(self.line)
        if sig is None:
            return
        self.signal = sig
        self._hist_prev = self.hist
        self.hist = self.line - sig


class _Cci:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tps: deque[float] = deque(maxlen=n)

    def update(self, h: float, l: float, c: float) -> float | None:
        tp = (h + l + c) / 3.0
        self._tps.append(tp)
        if len(self._tps) < self.n:
            return None
        window = list(self._tps)
        mid = sum(window) / self.n
        dev = sum(abs(x - mid) for x in window) / self.n
        if dev == 0:
            return 0.0
        return (tp - mid) / (0.015 * dev)


def bb_bands(closes: deque[float], n: int, k: float) -> tuple[float | None, float | None, float | None]:
    if len(closes) < n:
        return None, None, None
    window = list(closes)[-n:]
    mid = sum(window) / n
    var = sum((x - mid) ** 2 for x in window) / n
    st = sqrt(var)
    return mid, mid + k * st, mid - k * st
STRATEGY_SLUG = "tv-mema-x-4e6fab"

class MemaX4e6fabConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class MemaX4e6fab(Strategy):
    def __init__(self, config: MemaX4e6fabConfig) -> None:
        super().__init__(config)
        self.instrument = None
        for n in (1, 3, 5, 10, 20, 40):
            setattr(self, f"_e{n}", _Ema(n))
        self._legs = {1: False, 2: False, 3: False, 4: False}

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
        c = bar.close.as_double()
        e1 = self._e1.update(c)
        e5 = self._e5.update(c)
        e3 = self._e3.update(c)
        e10 = self._e10.update(c)
        e20 = self._e20.update(c)
        e40 = self._e40.update(c)
        if None in (e1, e5, e3, e10, e20, e40):
            return
        p1, p5 = self._e1.prev, self._e5.prev
        p3, p10 = self._e3.prev, self._e10.prev
        p5b, p20 = self._e5.prev, self._e20.prev
        p10b, p40 = self._e10.prev, self._e40.prev
        lc1 = p1 is not None and p5 is not None and crossed_over(p1, p5, e1, e5)
        lc2 = p3 is not None and p10 is not None and crossed_over(p3, p10, e3, e10)
        lc3 = p5b is not None and p20 is not None and crossed_over(p5b, p20, e5, e20)
        lc4 = p10b is not None and p40 is not None and crossed_over(p10b, p40, e10, e40)
        sc1, sc2, sc3, sc4 = e1 < e5, e3 < e10, e5 < e20, e10 < e40
        if lc1:
            self._legs[1] = True
        if lc2:
            self._legs[2] = True
        if lc3:
            self._legs[3] = True
        if lc4:
            self._legs[4] = True
        if sc1:
            self._legs[1] = False
        if sc2:
            self._legs[2] = False
        if sc3:
            self._legs[3] = False
        if sc4:
            self._legs[4] = False
        any_long = lc1 or lc2 or lc3 or lc4
        if any_long and self.portfolio.is_flat(iid):
            self._open(c, OrderSide.BUY)
        if not any(self._legs.values()) and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)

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
