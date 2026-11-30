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
from datetime import datetime
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    return sum(window) / len(window)


def et_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def et_date_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.date().isoformat()


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.v = alpha * x + (1.0 - alpha) * self.v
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


class _AtrRma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _HtfEma:
    """Pine security HTF EMA sampled on chart bar closes when HTF bucket completes."""

    def __init__(self, bucket_bars: int, ema_len: int) -> None:
        self.bucket = max(1, bucket_bars)
        self._ema = _Ema(ema_len)
        self._i = 0
        self.v: float | None = None
        self.prev: float | None = None

    def on_bar_close(self, c: float) -> None:
        self._i += 1
        if self._i >= self.bucket:
            self._i = 0
            self.prev = self.v
            self.v = self._ema.update(c)


class _Wt:
    def __init__(self, chlen: int, avglen: int) -> None:
        self._esa = _Ema(chlen)
        self._d = _Ema(chlen)
        self._tci = _Ema(avglen)
        self.wt1 = 0.0
        self.wt2 = 0.0
        self._hist: deque[float] = deque(maxlen=8)

    def update(self, src: float) -> tuple[float, float]:
        esa = self._esa.update(src)
        d = self._d.update(abs(src - esa))
        if d <= 0:
            return self.wt1, self.wt2
        ci = (src - esa) / (0.015 * d)
        tci = self._tci.update(ci)
        self.wt1 = tci
        self._hist.append(tci)
        if len(self._hist) >= 4:
            self.wt2 = sum(list(self._hist)[-4:]) / 4.0
        return self.wt1, self.wt2


class _SuperSmoother:
    def __init__(self, length: int) -> None:
        self.length = length
        self._f1: float | None = None
        self._f2: float | None = None
        self._p1: float | None = None

    def value(self, p: float) -> float:
        length = self.length
        a1 = math.exp(-(1.414 * math.pi / length))
        c2 = 2.0 * a1 * math.cos(math.radians(1.414 * 180.0 / length))
        c3 = -a1 * a1
        c1 = 1.0 - c2 - c3
        mid = (p + (self._p1 if self._p1 is not None else p)) * 0.5
        f = c1 * mid + c2 * (self._f1 or 0.0) + c3 * (self._f2 or 0.0)
        self._f2 = self._f1
        self._f1 = f
        self._p1 = p
        return f
STRATEGY_SLUG = "tv-ema48-ybfyy"


class Ema48YbfyyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 10
    tp_pct: PositiveFloat = 0.5
    sl_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Ema48Ybfyy(Strategy):
    def __init__(self, config: Ema48YbfyyConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema4 = _Ema(4)
        self._ema8 = _Ema(8)
        self._r_up = _Rma(int(config.rsi_len))
        self._r_down = _Rma(int(config.rsi_len))
        self._src_prev: float | None = None
        self._rsi_prev: float | None = None
        self._pe4 = self._pe8 = None
        self._entry: float | None = None
        self._tp = self._sl = None

    def _in_london_or_ny(self, ts_ns: int) -> bool:
        m = et_minutes(ts_ns)
        london = 60 <= m < 600
        newyork = 300 <= m < 840
        return london or newyork

    def _rsi_hl2(self, hl2: float) -> float | None:
        if self._src_prev is None:
            self._src_prev = hl2
            return None
        ch = hl2 - self._src_prev
        self._src_prev = hl2
        up = self._r_up.update(max(ch, 0.0))
        down = self._r_down.update(max(-ch, 0.0))
        if up is None or down is None:
            return None
        if down == 0:
            return 100.0
        if up == 0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + up / down))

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
        hl2 = (h + l) / 2.0
        ema4 = self._ema4.update(c)
        ema8 = self._ema8.update(c)
        rsi = self._rsi_hl2(hl2)
        ts = bar.ts_event
        time_ok = self._in_london_or_ny(ts)
        if not time_ok and not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = self._tp = self._sl = None
            self._pe4, self._pe8 = ema4, ema8
            self._rsi_prev = rsi
            return
        if self._entry is not None and self._tp is not None and self._sl is not None:
            if self.portfolio.is_net_long(iid) and (h >= self._tp or l <= self._sl):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._tp = self._sl = None
            elif self.portfolio.is_net_short(iid) and (l <= self._tp or h >= self._sl):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._tp = self._sl = None
        if rsi is None or self._pe4 is None or self._pe8 is None or self._rsi_prev is None:
            self._pe4, self._pe8 = ema4, ema8
            self._rsi_prev = rsi
            return
        long_sig = (
            crossed_over(self._pe4, self._pe8, ema4, ema8)
            and rsi > self._rsi_prev
            and crossed_over(self._rsi_prev, 50.0, rsi, 50.0)
            and time_ok
        )
        short_sig = (
            crossed_under(self._pe4, self._pe8, ema4, ema8)
            and rsi < self._rsi_prev
            and crossed_under(self._rsi_prev, 50.0, rsi, 50.0)
            and time_ok
        )
        self._pe4, self._pe8 = ema4, ema8
        self._rsi_prev = rsi
        tp = float(self.config.tp_pct) / 100.0
        sl = float(self.config.sl_pct) / 100.0
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
                self._entry = c
                self._tp = c * (1.0 + tp)
                self._sl = c * (1.0 - sl)
        elif short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
                self._entry = c
                self._tp = c * (1.0 - tp)
                self._sl = c * (1.0 + sl)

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
