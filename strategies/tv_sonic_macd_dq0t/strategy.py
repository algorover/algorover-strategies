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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
            return x
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Smma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
            return x
        self.v = (self.v * (self.length - 1) + x) / self.length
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


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain, self.avg_loss = gain, loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _MacdHist:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast = _Ema(fast)
        self.slow = _Ema(slow)
        self.sig = _Ema(sig)

    def update(self, c: float) -> tuple[float, float, float] | None:
        ef = self.fast.update(c)
        es = self.slow.update(c)
        macd = ef - es
        signal = self.sig.update(macd)
        return macd, signal, macd - signal
STRATEGY_SLUG = "tv-sonic-macd-dq0t"


class SonicMacdDq0tConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hilo_len: PositiveInt = 34
    fast_len: PositiveInt = 12
    slow_len: PositiveInt = 26
    signal_len: PositiveInt = 9
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SonicMacdDq0t(Strategy):
    def __init__(self, config: SonicMacdDq0tConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._pac_l = _Ema(int(config.hilo_len))
        self._pac_h = _Ema(int(config.hilo_len))
        self._macd = _MacdHist(int(config.fast_len), int(config.slow_len), int(config.signal_len))
        self._hisup = 0
        self._hisdown = 0
        self._conbuy = 0
        self._consell = 0
        self._prev_delta: float | None = None
        self._hisup_hist: deque[int] = deque(maxlen=6)
        self._macd_hist: deque[float] = deque(maxlen=6)
        self._hisdown_hist: deque[int] = deque(maxlen=6)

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
        pac_l = self._pac_l.update(l)
        pac_h = self._pac_h.update(h)
        m = self._macd.update(c)
        if m is None:
            return
        macd, _, delta = m
        if self._prev_delta is not None:
            if delta > self._prev_delta and delta > 0:
                self._hisup = 1
            elif delta < self._prev_delta:
                self._hisup = -1
            if delta < self._prev_delta and delta < 0:
                self._hisdown = 1
            elif delta > self._prev_delta:
                self._hisdown = -1
        self._prev_delta = delta
        self._hisup_hist.append(self._hisup)
        self._hisdown_hist.append(self._hisdown)
        self._macd_hist.append(macd)
        width = pac_h - pac_l
        if width <= 0:
            return
        hu5 = self._hisup_hist[-5] if len(self._hisup_hist) >= 5 else None
        hd5 = self._hisdown_hist[-5] if len(self._hisdown_hist) >= 5 else None
        macd5 = self._macd_hist[-5] if len(self._macd_hist) >= 5 else None
        if self._hisdown == 1 or macd < 0:
            self._conbuy = 1
        elif hu5 == 1 and macd5 is not None and macd5 > 0:
            self._conbuy = -1
        if self._hisup == 1 or macd > 0:
            self._consell = 1
        elif hd5 == 1 and macd5 is not None and macd5 < 0:
            self._consell = -1
        gobuy = (
            self._conbuy == 1
            and c - o < 2 * width
            and h - c < width / 2
            and self._hisup == 1
            and macd > 0
            and c - pac_h < 1.5 * width
            and c > o
            and h - c < c - o
            and c > pac_h
        )
        gosell = (
            self._consell == 1
            and o - c < 2 * width
            and c - l < width / 2
            and self._hisdown == 1
            and macd < 0
            and pac_l - c < 1.5 * width
            and c < o
            and c - l < o - c
            and c < pac_l
        )
        if gobuy and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif gosell and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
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
