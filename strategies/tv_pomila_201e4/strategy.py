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
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def ema_step(prev: float | None, x: float, n: int) -> float | None:
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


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


class _AdxLite:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tr = self._pdm = self._mdm = 0.0
        self._ph = self._pl = self._pc = None
        self._dxs: deque[float] = deque(maxlen=length)
        self.adx = 0.0

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up, dn = h - self._ph, self._pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        if self._tr == 0.0:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            self._ph, self._pl, self._pc = h, l, c
            return None
        self._tr = self._tr - self._tr / self.length + tr
        self._pdm = self._pdm - self._pdm / self.length + pdm
        self._mdm = self._mdm - self._mdm / self.length + mdm
        self._ph, self._pl, self._pc = h, l, c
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


def stoch_kd(closes: list[float], highs: list[float], lows: list[float], k_len: int, sk: int, d_len: int) -> tuple[float | None, float | None, float | None, float | None]:
    if len(closes) < k_len + sk + 2:
        return None, None, None, None
    raw: list[float] = []
    for i in range(sk):
        idx = len(closes) - sk + i
        c = closes[idx]
        lo = min(lows[idx - k_len + 1 : idx + 1])
        hi = max(highs[idx - k_len + 1 : idx + 1])
        raw.append(100.0 * (c - lo) / (hi - lo) if hi != lo else 50.0)
    k = sum(raw) / len(raw)
    ks = [k]
    for j in range(1, d_len):
        idx = len(closes) - sk - j
        if idx < k_len:
            break
        c = closes[idx]
        lo = min(lows[idx - k_len + 1 : idx + 1])
        hi = max(highs[idx - k_len + 1 : idx + 1])
        ks.append(100.0 * (c - lo) / (hi - lo) if hi != lo else 50.0)
    d = sum(ks) / len(ks) if ks else k
    prev_k = ks[1] if len(ks) > 1 else k
    prev_d = d
    return k, d, prev_k, prev_d


def ny_session_active(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    hm = dt.hour * 60 + dt.minute
    return 9 * 60 + 30 <= hm < 16 * 60
STRATEGY_SLUG = "tv-pomila-201e4"


class Pomila201e4Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_len: PositiveInt = 10
    multiplier: PositiveFloat = 3.0
    use_tr_atr: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_total_exposure_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0


class Pomila201e4(Strategy):
    def __init__(self, config: Pomila201e4Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(int(config.atr_len))
        self._src: deque[float] = deque(maxlen=4)
        self.up = self.dn = None
        self.up1 = self.dn1 = None
        self.trend = 1
        self.prev_trend = 1

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        src = (h + l) / 2.0
        self._src.append(src)
        atr = self._atr.update(h, l, c)
        if atr is None or len(self._src) < 2:
            return
        mult = float(self.config.multiplier)
        up = src - mult * atr
        up1 = self.up if self.up is not None else up
        up = max(up, up1) if len(self._src) >= 2 and self._src[-2] > up1 else up
        dn = src + mult * atr
        dn1 = self.dn if self.dn is not None else dn
        dn = min(dn, dn1) if len(self._src) >= 2 and self._src[-2] < dn1 else dn
        self.prev_trend = self.trend
        if self.trend == -1 and c > dn1:
            self.trend = 1
        elif self.trend == 1 and c < up1:
            self.trend = -1
        buy = self.trend == 1 and self.prev_trend == -1
        sell = self.trend == -1 and self.prev_trend == 1
        if buy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        if sell:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
        self.up, self.dn, self.up1, self.dn1 = up, dn, up1, dn1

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
