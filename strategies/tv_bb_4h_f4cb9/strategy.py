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


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.length:
            return None
        return sum(self.buf) / len(self.buf)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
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
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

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
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / lo)


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


class _SupertrendMtf:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _Atr(period)
        self.trend_up = 0.0
        self.trend_dn = 0.0
        self.trend = 1
        self._prev_c: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, int]:
        prev_trend = self.trend
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None or self._prev_c is None:
            self._prev_c = c
            return self.trend, prev_trend
        up = hl2 - self.factor * atr
        dn = hl2 + self.factor * atr
        if self._prev_c > self.trend_up:
            self.trend_up = max(up, self.trend_up)
        else:
            self.trend_up = up
        if self._prev_c < self.trend_dn:
            self.trend_dn = min(dn, self.trend_dn)
        else:
            self.trend_dn = dn
        if c > self.trend_dn:
            self.trend = 1
        elif c < self.trend_up:
            self.trend = -1
        self._prev_c = c
        return self.trend, prev_trend


class _TimeVwap:
    def __init__(self, window_ms: int, min_bars: int) -> None:
        self.window_ms = window_ms
        self.min_bars = min_bars
        self._pts: deque[tuple[int, float, float, float]] = deque()

    def update(self, ts_ns: int, src: float, vol: float) -> tuple[float | None, float | None]:
        ts_ms = ts_ns // 1_000_000
        self._pts.append((ts_ms, src * vol, vol, src * src * vol))
        cutoff = ts_ms - self.window_ms
        while self._pts and self._pts[0][0] < cutoff:
            self._pts.popleft()
        if len(self._pts) < self.min_bars:
            return None, None
        sum_sv = sum(p[1] for p in self._pts)
        sum_v = sum(p[2] for p in self._pts)
        sum_s2v = sum(p[3] for p in self._pts)
        if sum_v <= 0:
            return None, None
        vwap = sum_sv / sum_v
        var = max(sum_s2v / sum_v - vwap * vwap, 0.0)
        return vwap, math.sqrt(var)
STRATEGY_SLUG = "tv-bb-4h-f4cb9"


class Bb4hF4cb9Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    mult: PositiveFloat = 1.8
    vol_len: PositiveInt = 20
    trend_len: PositiveInt = 80
    rsi_len: PositiveInt = 14
    use_filters: bool = True
    use_long: bool = True
    use_short: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class Bb4hF4cb9(Strategy):
    def __init__(self, config: Bb4hF4cb9Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=int(config.length) + 2)
        self._vols: deque[float] = deque(maxlen=int(config.vol_len) + 2)
        self._trend = _Sma(int(config.trend_len))
        self._rsi = _Rsi(int(config.rsi_len))
        self._in_long = False
        self._in_short = False
        self._pc = self._pu = self._pl = None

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
        vol = float(bar.volume)
        self._closes.append(c)
        self._vols.append(vol)
        basis = sma_tail(self._closes, int(self.config.length))
        dev = stdev_tail(list(self._closes), int(self.config.length))
        if basis is None or dev is None:
            return
        upper = basis + float(self.config.mult) * dev
        lower = basis - float(self.config.mult) * dev
        trend = self._trend.update(c)
        rsi = self._rsi.update(c)
        if trend is None or rsi is None:
            self._pc, self._pu, self._pl = c, upper, lower
            return
        vl = int(self.config.vol_len)
        vol_ma = sma_tail(self._vols, vl) if len(self._vols) >= vl else None
        filt = bool(self.config.use_filters)
        vol_ok_l = (not filt) or (vol_ma is not None and vol > vol_ma * 1.05)
        vol_ok_s = (not filt) or (vol_ma is not None and vol > vol_ma * 1.2)
        tr_ok_l = (not filt) or c > trend
        tr_ok_s = (not filt) or c < trend
        rsi_ok_s = (not filt) or rsi < 85
        pc, pu, pl = self._pc, self._pu, self._pl
        enter_l = bool(self.config.use_long) and pc is not None and pu is not None and pl is not None
        enter_l = enter_l and crossed_over(pc, pl, c, lower) and not self._in_long and vol_ok_l and tr_ok_l
        exit_l = bool(self.config.use_long) and pc is not None and pu is not None and crossed_over(pc, pu, c, upper) and self._in_long
        enter_s = bool(self.config.use_short) and pc is not None and pu is not None and pl is not None
        enter_s = enter_s and crossed_under(pc, pu, c, upper) and not self._in_short and vol_ok_s and tr_ok_s and rsi_ok_s
        exit_s = bool(self.config.use_short) and pc is not None and pl is not None and crossed_under(pc, pl, c, lower) and self._in_short
        if enter_l:
            self._in_long = True
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if exit_l:
            self._in_long = False
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
        if enter_s:
            self._in_short = True
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if exit_s:
            self._in_short = False
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
        self._pc, self._pu, self._pl = c, upper, lower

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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
