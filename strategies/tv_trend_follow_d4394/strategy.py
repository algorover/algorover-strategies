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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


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


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.length:
            return None
        return sum(self.buf) / len(self.buf)


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.macd: float | None = None
        self.signal: float | None = None
        self.delta: float | None = None
        self._prev_delta: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        ef = self._fast.update(c)
        es = self._slow.update(c)
        if ef is None or es is None:
            return None, None
        self.macd = ef - es
        self.signal = self._sig.update(self.macd)
        if self.signal is None:
            return None, None
        self._prev_delta = self.delta
        self.delta = self.macd - self.signal
        return self._prev_delta, self.delta


class _T3:
    def __init__(self, length: int, factor: float = 0.1) -> None:
        self.length = length
        self.factor = factor
        self._e1 = _Ema(length)
        self._e2 = _Ema(length)
        self._e3 = _Ema(length)
        self._e4 = _Ema(length)
        self._e5 = _Ema(length)
        self._e6 = _Ema(length)
        self.value: float | None = None

    def _gd(self, ema_outer: _Ema, ema_inner: _Ema, x: float) -> float | None:
        e1 = ema_outer.update(x)
        if e1 is None:
            return None
        e2 = ema_inner.update(e1)
        if e2 is None:
            return None
        return e1 * (1.0 + self.factor) - e2 * self.factor

    def update(self, x: float) -> float | None:
        g1 = self._gd(self._e1, self._e2, x)
        if g1 is None:
            return None
        g2 = self._gd(self._e3, self._e4, g1)
        if g2 is None:
            return None
        g3 = self._gd(self._e5, self._e6, g2)
        if g3 is None:
            return None
        self.value = g3
        return g3


def donchian_mid(highs: deque[float], lows: deque[float], length: int) -> float | None:
    if len(highs) < length or len(lows) < length:
        return None
    hh = max(list(highs)[-length:])
    ll = min(list(lows)[-length:])
    return (hh + ll) / 2.0
STRATEGY_SLUG = "tv-trend-follow-d4394"


class TrendFollowD4394Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 8
    times_bigger: PositiveFloat = 2.0
    crumb_size: PositiveFloat = 1400.0
    crumb_size2: PositiveFloat = 2100.0
    big_candle_size: PositiveFloat = 3800.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class TrendFollowD4394(Strategy):
    def __init__(self, config: TrendFollowD4394Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema_len))
        self._opens: deque[float] = deque(maxlen=4)
        self._closes: deque[float] = deque(maxlen=4)
        self._buy_prev = 0.0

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
        o, c = bar.open.as_double(), bar.close.as_double()
        ema = self._ema.update(c)
        if ema is None:
            self._opens.append(o)
            self._closes.append(c)
            return
        ema_alert = 1 if ema > o else 0
        candle_size = c - o
        green = 1 if c > o else 0
        prev_candle_size = self._closes[-1] - self._opens[-1] if self._closes else 0.0
        prev_green = 1 if self._closes and self._closes[-1] > self._opens[-1] else 0
        cs = float(self.config.crumb_size)
        cs2 = float(self.config.crumb_size2)
        bcs = float(self.config.big_candle_size)
        tb = float(self.config.times_bigger)
        crumb = int((green == 1 and candle_size <= cs) or (green == 0 and -candle_size <= cs))
        big_crumb = int(
            (green == 1 and cs < candle_size <= cs2) or (green == 0 and cs < -candle_size <= cs2)
        )
        p_small = int(
            (prev_green == 1 and prev_candle_size <= cs) or (prev_green == 0 and -prev_candle_size <= cs)
        )
        p_big = int(
            (prev_green == 1 and cs < prev_candle_size <= cs2)
            or (prev_green == 0 and cs < -prev_candle_size <= cs2)
        )
        big_candle = int(
            (green == 1 and p_big == 1 and candle_size >= abs(tb * prev_candle_size))
            or (green == 1 and p_small == 1 and candle_size >= bcs)
            or (
                green == 1
                and p_small == 0
                and p_big == 0
                and candle_size >= abs(tb * prev_candle_size)
            )
        )
        buy = 0 if (crumb == 0 and big_crumb == 0 and green == 0) or (green == 1 and big_candle == 1) or ema_alert == 0 else 1
        if crossed_over(self._buy_prev, 0.5, float(buy), 0.5):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if crossed_under(self._buy_prev, 0.5, float(buy), 0.5) and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        self._buy_prev = float(buy)
        self._opens.append(o)
        self._closes.append(c)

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
