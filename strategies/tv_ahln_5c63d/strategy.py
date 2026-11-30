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

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(list(values)[-length:]) / length


def highest_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(list(values)[-length:])


def lowest_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(list(values)[-length:])


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    m = sum(w) / length
    return math.sqrt(sum((x - m) ** 2 for x in w) / length)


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
        self.v: float | None = None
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
        self.prev = self.v
        if lo == 0:
            self.v = 100.0
        else:
            rs = g / lo
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


def macd_step(closes: deque[float], fast: int, slow: int, sig: int) -> tuple[float | None, float | None, float | None]:
    if len(closes) < slow + sig:
        return None, None, None
    ema_f = ema_s = None
    hist: list[float] = []
    macd_line = signal_line = None
    for c in closes:
        ema_f = ema_step(ema_f, c, fast)
        ema_s = ema_step(ema_s, c, slow)
        if ema_f is None or ema_s is None:
            continue
        macd_line = ema_f - ema_s
        signal_line = ema_step(signal_line, macd_line, sig)
        if signal_line is not None:
            hist.append(macd_line - signal_line)
    if not hist:
        return None, None, None
    return macd_line, signal_line, hist[-1]


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def chicago_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/Chicago"))
    return dt.hour * 60 + dt.minute


def ny_session(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    hm = dt.hour * 60 + dt.minute
    return 9 * 60 + 30 <= hm < 16 * 60
STRATEGY_SLUG = "tv-ahln-5c63d"

class Ahln5c63dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema: PositiveInt = 50
    slow_ema: PositiveInt = 200
    vol_len: PositiveInt = 20
    breakout_len: PositiveInt = 20
    risk_atr: PositiveFloat = 1.5
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class Ahln5c63d(Strategy):
    def __init__(self, config: Ahln5c63dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ef = _Ema(int(config.fast_ema))
        self._es = _Ema(int(config.slow_ema))
        self._atr = _Atr(14)
        self._vols: deque[float] = deque(maxlen=500)
        self._highs: deque[float] = deque(maxlen=500)
        self._lows: deque[float] = deque(maxlen=500)
        self._stop_price = None
        self._side = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c, v = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.volume.as_double()
        self._vols.append(v)
        self._highs.append(h)
        self._lows.append(l)
        ef = self._ef.update(c)
        es = self._es.update(c)
        atr = self._atr.update(h, l, c)
        vol_ma = sma_tail(self._vols, int(self.config.vol_len))
        hi_lb = highest_tail(self._highs, int(self.config.breakout_len))
        lo_lb = lowest_tail(self._lows, int(self.config.breakout_len))
        if ef is None or es is None or atr is None or vol_ma is None or hi_lb is None or lo_lb is None or len(self._highs) < int(self.config.breakout_len) + 2:
            return
        prev_hi = list(self._highs)[-int(self.config.breakout_len) - 1]
        prev_lo = list(self._lows)[-int(self.config.breakout_len) - 1]
        bull = ef > es
        bear = ef < es
        bull_brk = c > prev_hi and c > o and v > vol_ma * 1.5
        bear_brk = c < prev_lo and c < o and v > vol_ma * 1.5
        if self._stop_price is not None:
            if self._side == OrderSide.BUY and l <= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._side = None
            elif self._side == OrderSide.SELL and h >= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._side = None
        if bull and bull_brk and self.portfolio.is_flat(iid):
            self._open(c, OrderSide.BUY)
            self._stop_price, self._side = c - atr * float(self.config.risk_atr), OrderSide.BUY
        elif bear and bear_brk and self.portfolio.is_flat(iid):
            self._open(c, OrderSide.SELL)
            self._stop_price, self._side = c + atr * float(self.config.risk_atr), OrderSide.SELL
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
