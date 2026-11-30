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


def nse_session_active(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Kolkata"))
    hm = dt.hour * 60 + dt.minute
    return 9 * 60 + 15 <= hm < 14 * 60 + 55
STRATEGY_SLUG = "tv-elite-orb-6e449"


class EliteOrb6e449Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    orb_minutes: PositiveInt = 30
    max_trades: PositiveInt = 4
    orb_buffer_pct: PositiveFloat = 5.0
    tp_mult: PositiveFloat = 1.0
    long_only: bool = False
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_total_exposure_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0


class EliteOrb6e449(Strategy):
    def __init__(self, config: EliteOrb6e449Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._e9 = _Ema(9)
        self._e21 = _Ema(21)
        self._o_h = self._o_l = None
        self._ready = False
        self._trades = 0
        self._sess_day = None
        self._stop_price = self._limit_price = None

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
        self._e9.update(c)
        self._e21.update(c)
        et = session_minutes_et(bar.ts_event)
        s_start, s_end, orb_end, flat_at = 570, 780, 570 + int(self.config.orb_minutes), 765
        in_sess = s_start <= et < s_end
        in_orb = s_start <= et < orb_end
        in_trade = orb_end <= et < flat_at
        at_flat = flat_at <= et < flat_at + 5
        day = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=ZoneInfo("America/New_York")).date()
        if self._sess_day != day and in_sess:
            self._o_h = h
            self._o_l = l
            self._ready = False
            self._trades = 0
            self._sess_day = day
        if not in_sess:
            if not self.portfolio.is_flat(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._limit_price = None
            return
        if in_orb and self._o_h is not None and self._o_l is not None:
            self._o_h = max(self._o_h, h)
            self._o_l = min(self._o_l, l)
        if et >= orb_end and self._o_h is not None and self._o_l is not None:
            self._ready = True
        if at_flat and not self.portfolio.is_flat(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._stop_price = self._limit_price = None
        if self.portfolio.is_net_long(iid) and self._stop_price and self._limit_price:
            if l <= self._stop_price or h >= self._limit_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price and self._limit_price:
            if h >= self._stop_price or l <= self._limit_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._limit_price = None
        if not self._ready or self._o_h is None or self._o_l is None:
            return
        ow = self._o_h - self._o_l
        if ow <= 0:
            return
        buf = ow * float(self.config.orb_buffer_pct) / 100.0
        go_long = in_trade and c > self._o_h + buf and self._trades < int(self.config.max_trades)
        go_short = (
            in_trade
            and not bool(self.config.long_only)
            and c < self._o_l - buf
            and self._trades < int(self.config.max_trades)
        )
        if go_long and self.portfolio.is_flat(iid):
            self._open(c, OrderSide.BUY)
            self._stop_price = self._o_l
            self._limit_price = c + ow * float(self.config.tp_mult)
            self._trades += 1
        if go_short and self.portfolio.is_flat(iid):
            self._open(c, OrderSide.SELL)
            self._stop_price = self._o_h
            self._limit_price = c - ow * float(self.config.tp_mult)
            self._trades += 1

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
