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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


class _EmaSeed:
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


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _EmaSeed(fast)
        self._slow = _EmaSeed(slow)
        self._sig = _EmaSeed(sig)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        f = self._fast.update(x)
        s = self._slow.update(x)
        if f is None or s is None:
            return None, None
        self.line = f - s
        sig = self._sig.update(self.line)
        if sig is None:
            return self.line, None
        self.signal = sig
        return self.line, sig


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


class _VwapSession:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def step(self, day_key: str, tp: float, vol: float) -> float | None:
        if day_key != self._day:
            self._day = day_key
            self._pv = self._vol = 0.0
        if vol <= 0:
            return self.value
        self._pv += tp * vol
        self._vol += vol
        self.value = self._pv / self._vol
        return self.value


def rising(values: deque[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    tail = list(values)[-(n + 1) :]
    return all(tail[i] > tail[i - 1] for i in range(1, len(tail)))


def falling(values: deque[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    tail = list(values)[-(n + 1) :]
    return all(tail[i] < tail[i - 1] for i in range(1, len(tail)))
STRATEGY_SLUG = "tv-obv-macd-ae5fb"


class ObvMacdAe5fbConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 12
    slow_len: PositiveInt = 26
    sig_len: PositiveInt = 9
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ObvMacdAe5fb(Strategy):
    def __init__(self, config: ObvMacdAe5fbConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._obv_alt = 0.0
        self._macd_f = _EmaSeed(int(config.fast_len))
        self._macd_s = _EmaSeed(int(config.slow_len))
        self._macd_sig = _EmaSeed(int(config.sig_len))
        self._macd_line = self._signal = None
        self._prev_macd = self._prev_sig = None
        self._macd_hist: deque[float] = deque(maxlen=8)
        self._price_macd = _Macd(12, 26, 9)
        self._lows: deque[float] = deque(maxlen=8)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c, vol = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        self._lows.append(l)
        chng = 0
        if self._prev_close is not None:
            if c < self._prev_close and o < c:
                chng = 1
            elif c > self._prev_close:
                chng = 1
            else:
                chng = -1
        self._obv_alt += math.copysign(vol, chng)
        f = self._macd_f.update(self._obv_alt)
        s = self._macd_s.update(self._obv_alt)
        if f is None or s is None:
            self._prev_close, self._prev_open = c, o
            return
        line = f - s
        sig = self._macd_sig.update(line)
        if sig is None:
            self._prev_close, self._prev_open = c, o
            return
        self._macd_hist.append(line - sig)
        p_line, p_sig = self._price_macd.update(c)
        pm, ps = self._prev_macd, self._prev_sig
        self._prev_macd, self._prev_sig = line, sig
        self._macd_line, self._signal = line, sig
        self._prev_close, self._prev_open = c, o
        if pm is None or ps is None or len(self._macd_hist) < 3 or p_line is None or p_sig is None:
            return
        macdrise = self._macd_hist[-1] > self._macd_hist[-2] > self._macd_hist[-3]
        long_cond = crossed_over(pm, ps, line, sig) and macdrise
        macdfall = self._macd_hist[-1] < self._macd_hist[-2]
        macdsell = line < sig
        short_cond = macdfall and macdsell and p_line < p_sig and falling(self._lows, 2)
        if long_cond and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
        if short_cond and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)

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
