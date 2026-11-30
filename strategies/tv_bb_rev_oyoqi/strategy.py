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


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denom = sum((i - x_mean) ** 2 for i in range(length))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def wma_list(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def hma_list(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_list(values, half)
    w_full = wma_list(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_list([2.0 * w_half - w_full], sqrt_l)


def alma(values: list[float], length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = offset * (length - 1)
    s = length / max(sigma, 1e-9)
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0:
        return None
    return total / norm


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


class _VwapDay:
    def __init__(self) -> None:
        self._day: int | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def update(self, day: int, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = typical * vol
            self._vol = vol
        else:
            self._pv += typical * vol
            self._vol += vol
        if self._vol <= 0:
            return None
        self.value = self._pv / self._vol
        return self.value


class _KahlmanHull:
    def __init__(self, gain: float) -> None:
        self.g = gain / 10000.0
        self.kf = 0.0
        self.velo = 0.0
        self.ready = False

    def update(self, x: float) -> float:
        if not self.ready:
            self.kf = x
            self.ready = True
            return x
        dk = x - self.kf
        smooth = self.kf + dk * math.sqrt(self.g * 2.0)
        self.velo = self.velo + self.g * dk
        self.kf = smooth + self.velo
        return self.kf


class _EmaState:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = ema_step(self.value, x, self.length)
        return float(self.value)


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


from datetime import datetime, timezone


class _TaSupertrend:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self.atr = _Rma(period)
        self._pc: float | None = None
        self._pu: float | None = None
        self._pl: float | None = None
        self.direction: int = 1

    def update(self, h: float, l: float, c: float, src: float) -> tuple[int, int]:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        atr = self.atr.update(tr)
        self._pc = c
        prev = self.direction
        if atr is None:
            return prev, prev
        up = src - self.factor * atr
        dn = src + self.factor * atr
        if self._pu is not None and not (up < self._pu or c > self._pu):
            up = self._pu
        if self._pl is not None and not (dn > self._pl or c < self._pl):
            dn = self._pl
        if prev == 1 and c < (self._pu if self._pu is not None else up):
            self.direction = -1
        elif prev == -1 and c > (self._pl if self._pl is not None else dn):
            self.direction = 1
        self._pu, self._pl = up, dn
        return prev, self.direction


def tv_v2_dow_to_iso(tv_dow: int) -> int:
    return 7 if tv_dow == 1 else tv_dow - 1


def pine_bb_value(
    close: float,
    open_: float,
    high: float,
    low: float,
    prev_close: float,
    prev_open: float,
    *,
    bullish: bool,
) -> float:
    def mx(a: float, b: float) -> float:
        return a if a >= b else b

    if bullish:
        if close < open_:
            return mx(high - low, close - open_) if prev_close > open_ else high - low
        if close > open_:
            return mx(prev_close - low, high - close) if prev_close > open_ else mx(open_ - low, high - close)
        if high - close > close - low:
            return mx(prev_close - open_, high - low) if prev_close > open_ else high - low
        if high - close < close - low:
            return mx(close - low, high - close) if close > open_ else open_ - low
        return mx(prev_close - open_, high - close) if close > open_ else (
            mx(open_ - low, high - close) if prev_close < open_ else high - low
        )
    if close < open_:
        return mx(close - open_, high - low) if prev_close > open_ else high - low
    if close > open_:
        return mx(prev_close - low, high - close) if prev_close > open_ else mx(open_ - low, high - close)
    if high - close > close - low:
        return mx(prev_close - open_, high - low) if prev_close > open_ else high - low
    if high - close < close - low:
        return mx(close - low, high - close) if close > open_ else open_ - low
    return mx(prev_close - open_, high - close) if close > open_ else (
        mx(open_ - low, high - close) if prev_close < open_ else high - low
    )


class _CyberCycle:
    def __init__(self, alpha: float, lag: int) -> None:
        self.alpha = alpha
        self._alpha2 = 1.0 / (lag + 1)
        self._smooth: deque[float] = deque(maxlen=4)
        self._cycle_hist: deque[float] = deque(maxlen=4)
        self._signal: float | None = None
        self._prev_signal: float | None = None
        self.cycle: float | None = None

    def update(self, src: float) -> tuple[float | None, float | None, float | None]:
        self._smooth.append(src)
        if len(self._smooth) < 4:
            return None, None, None
        sm = (self._smooth[-1] + 2 * self._smooth[-2] + 2 * self._smooth[-3] + self._smooth[-4]) / 6.0
        if len(self._cycle_hist) < 8:
            cy = (src - 2 * self._smooth[-2] + self._smooth[-3]) / 4.0
        else:
            a = self.alpha
            cy = (1 - 0.5 * a) ** 2 * (sm - 2 * self._smooth[-2] + self._smooth[-3]) + 2 * (1 - a) * self._cycle_hist[-1] - (1 - a) ** 2 * self._cycle_hist[-2]
        self._cycle_hist.append(cy)
        self.cycle = cy
        prev_sig = self._signal
        if self._signal is None:
            self._signal = cy
        else:
            self._signal = self._alpha2 * cy + (1 - self._alpha2) * self._signal
        self._prev_signal = prev_sig
        return cy, self._signal, prev_sig
STRATEGY_SLUG = "tv-bb-rev-oyoqi"


class BbRevOyoqiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ema_len: PositiveInt = 200
    rr: PositiveFloat = 1.5
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BbRevOyoqi(Strategy):
    def __init__(self, config: BbRevOyoqiConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=int(config.bb_len) + 5)
        self._ema = _EmaState(int(config.ema_len))
        self._prev_bar = None
        self._stop_long = self._stop_short = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _bands(self) -> tuple[float, float, float] | None:
        n = int(self.config.bb_len)
        if len(self._closes) < n:
            return None
        win = list(self._closes)[-n:]
        basis = sum(win) / n
        var = sum((x - basis) ** 2 for x in win) / n
        dev = float(self.config.bb_mult) * math.sqrt(var)
        return basis, basis + dev, basis - dev

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        bands = self._bands()
        ema = self._ema.update(c)
        if bands is None or ema is None or self._prev_bar is None:
            self._prev_bar = (o, h, l, c)
            return
        basis, upper, lower = bands
        po, ph, pl, pc = self._prev_bar
        rev_long = c > o and pc < po
        rev_short = c < o and pc > po
        entry_long = pl <= lower and l <= lower and l > ema and ph >= lower
        entry_short = ph >= upper and h >= upper and h < ema and pl <= upper
        rr = float(self.config.rr)
        if rev_long and entry_long and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_long = ((c / upper - 1) / rr + 1) * c
            self._open(c, OrderSide.BUY)
        if rev_short and entry_short and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_short = ((c / lower - 1) / rr + 1) * c
            self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid):
            if h >= upper or (self._stop_long is not None and l <= self._stop_long):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_long = None
        if self.portfolio.is_net_short(iid):
            if l <= lower or (self._stop_short is not None and h >= self._stop_short):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_short = None
        self._prev_bar = (o, h, l, c)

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
