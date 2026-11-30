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


class _EhlersSmoothedRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=4)
        self._prev_x: float | None = None
        self._ups: deque[float] = deque(maxlen=length)
        self._downs: deque[float] = deque(maxlen=length)
        self.value = 0.0

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < 4:
            return None
        cs = list(self._closes)
        x = (cs[-1] + 2 * cs[-2] + 2 * cs[-3] + cs[-4]) / 6.0
        up = down = 0.0
        if self._prev_x is not None:
            if x > self._prev_x:
                up = x - self._prev_x
            elif x < self._prev_x:
                down = self._prev_x - x
        self._prev_x = x
        self._ups.append(up)
        self._downs.append(down)
        if len(self._ups) < self.length:
            return None
        cu, cd = sum(self._ups), sum(self._downs)
        self.value = cu / (cu + cd) if cu + cd else 0.0
        return self.value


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
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


def vwma_tail(prices: deque[float], vols: deque[float], length: int) -> float | None:
    if len(prices) < length:
        return None
    ps = list(prices)[-length:]
    vs = list(vols)[-length:]
    denom = sum(vs)
    if denom <= 0:
        return None
    return sum(p * v for p, v in zip(ps, vs)) / denom


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / len(window)
    return math.sqrt(sum((x - mean) ** 2 for x in window) / len(window))


def linreg_ab(y: deque[float], x: deque[float], length: int) -> tuple[float, float] | None:
    if len(y) < length:
        return None
    ys = list(y)[-length:]
    xs = list(x)[-length:]
    n = float(length)
    ybar = sum(ys) / n
    xbar = sum(xs) / n
    num = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(xs, ys))
    den = sum((xi - xbar) ** 2 for xi in xs)
    if den == 0:
        return None
    b = num / den
    return ybar - b * xbar, b
STRATEGY_SLUG = "tv-st-sdi-596bc"


class StSdi596bcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    factor: PositiveFloat = 1.8
    di_len: PositiveInt = 3
    di_smooth: PositiveInt = 7
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_total_exposure_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0


class StSdi596bc(Strategy):
    def __init__(self, config: StSdi596bcConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _AtrRma(int(config.atr_period))
        self._band = 0.0
        self._dir = 1
        self._prev_dir: int | None = None
        self._tr_rma = _Rma(int(config.di_len))
        self._pdm_rma = _Rma(int(config.di_len))
        self._mdm_rma = _Rma(int(config.di_len))
        self._plus_ema: float | None = None
        self._minus_ema: float | None = None
        self._ph: float | None = None
        self._pl: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _supertrend(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None
        hl2 = (h + l) / 2.0
        upper, lower = hl2 + float(self.config.factor) * atr, hl2 - float(self.config.factor) * atr
        if self._dir == 1:
            self._band = max(self._band, lower) if self._band else lower
            if c < self._band:
                self._dir, self._band = -1, upper
        else:
            self._band = min(self._band, upper) if self._band else upper
            if c > self._band:
                self._dir, self._band = 1, lower
        return self._band, self._dir

    def _di(self, h: float, l: float) -> tuple[float | None, float | None]:
        if self._ph is None:
            self._ph, self._pl = h, l
            return None, None
        up, down = h - self._ph, self._pl - l
        pdm = up if up > down and up > 0 else 0.0
        mdm = down if down > up and down > 0 else 0.0
        self._ph, self._pl = h, l
        tr = self._tr_rma.update(max(h - l, abs(h - self._ph), abs(l - self._ph)) if self._ph else h - l)
        p = self._pdm_rma.update(pdm)
        m = self._mdm_rma.update(mdm)
        if tr is None or tr == 0 or p is None or m is None:
            return None, None
        plus = 100.0 * p / tr
        minus = 100.0 * m / tr
        self._plus_ema = ema_step(self._plus_ema, plus, int(self.config.di_smooth))
        self._minus_ema = ema_step(self._minus_ema, minus, int(self.config.di_smooth))
        return self._plus_ema, self._minus_ema

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        st = self._supertrend(h, l, c)
        plus, minus = self._di(h, l)
        if st is None or plus is None or minus is None:
            return
        _, direction = st
        pine_dir = -1 if direction == 1 else 1
        up_flip = self._prev_dir is not None and pine_dir != self._prev_dir and pine_dir == -1
        down_flip = self._prev_dir is not None and pine_dir != self._prev_dir and pine_dir == 1
        long_sig = plus > minus and (up_flip or pine_dir == -1)
        short_sig = plus < minus and (down_flip or pine_dir == 1)
        self._prev_dir = pine_dir
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        if short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
