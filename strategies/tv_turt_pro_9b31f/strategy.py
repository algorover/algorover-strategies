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

import random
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


class _Atr:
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


class _Mfi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tp: float | None = None
        self._pos: deque[float] = deque(maxlen=length)
        self._neg: deque[float] = deque(maxlen=length)

    def update(self, h: float, l: float, c: float, vol: float) -> float | None:
        tp = (h + l + c) / 3.0
        if self._tp is None:
            self._tp = tp
            return None
        raw = tp * vol
        if tp > self._tp:
            self._pos.append(raw)
            self._neg.append(0.0)
        else:
            self._pos.append(0.0)
            self._neg.append(raw)
        self._tp = tp
        if len(self._pos) < self.length:
            return None
        sp, sn = sum(self._pos), sum(self._neg)
        if sn == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + sp / sn)


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.prev_hist: float | None = None

    def update(self, c: float) -> tuple[float, float, float] | None:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return None
        line = f - s
        sig = self._sig.update(line)
        if sig is None:
            return None
        hist = line - sig
        out = (line, sig, hist)
        self.prev_hist = hist
        return out


class _Rsi:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        d = c - self._prev
        self._prev = c
        up = max(d, 0.0)
        dn = max(-d, 0.0)
        au = self._rma.update(up)
        ad = self._rma.update(dn)
        if au is None or ad is None:
            return None
        if ad == 0:
            return 100.0
        rs = au / ad
        return 100.0 - 100.0 / (1.0 + rs)
STRATEGY_SLUG = "tv-turt-pro-9b31f"


class TurtPro9b31fConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    doch_up: PositiveInt = 13
    doch_dn: PositiveInt = 11
    atr_len: PositiveInt = 2
    atr_filter_len: PositiveInt = 20
    use_atr_filter: bool = True
    use_atr_stop: bool = True
    atr_stop_mult: PositiveFloat = 0.8
    atr_risk_offset: PositiveFloat = 1.5
    use_shorts: bool = False
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TurtPro9b31f(Strategy):
    def __init__(self, config: TurtPro9b31fConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=int(config.doch_up) + 4)
        self._lows: deque[float] = deque(maxlen=int(config.doch_dn) + 4)
        self._atr = _Atr(int(config.atr_len))
        self._atr_hist: deque[float] = deque(maxlen=int(config.atr_filter_len) + 2)
        self._stop_price: float | None = None
        self._prev_o: float | None = None
        self._prev_c: float | None = None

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
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        src = (h + l + c) / 3.0
        self._highs.append(h)
        self._lows.append(l)
        atr = self._atr.update(h, l, c)
        if atr is None or len(self._highs) <= int(self.config.doch_up) or len(self._lows) <= int(self.config.doch_dn):
            self._prev_o, self._prev_c = o, c
            return
        self._atr_hist.append(atr)
        up = max(list(self._highs)[-(int(self.config.doch_up) + 1) : -1])
        dn = min(list(self._lows)[-(int(self.config.doch_dn) + 1) : -1])
        atr_avg = sma_tail(self._atr_hist, int(self.config.atr_filter_len))
        volatile = not self.config.use_atr_filter or (atr_avg is not None and atr > atr_avg)
        long_sig = volatile and (src > o or (self._prev_c is not None and src > self._prev_c)) and c > up
        short_sig = volatile and (src < o or (self._prev_c is not None and src < self._prev_c)) and c < dn
        if self._stop_price is not None:
            if self.portfolio.is_net_long(iid) and l <= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = None
            elif self.portfolio.is_net_short(iid) and h >= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = None
            elif not self.config.use_shorts and self.portfolio.is_net_long(iid) and c < dn:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = None
        if long_sig and (self.portfolio.is_flat(iid) or self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            if self.config.use_atr_stop:
                self._stop_price = c - atr * float(self.config.atr_stop_mult)
        if self.config.use_shorts and short_sig and (self.portfolio.is_flat(iid) or self.portfolio.is_net_long(iid)):
            self._open(c, OrderSide.SELL)
            if self.config.use_atr_stop:
                self._stop_price = c + atr * float(self.config.atr_stop_mult)
        self._prev_o, self._prev_c = o, c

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
