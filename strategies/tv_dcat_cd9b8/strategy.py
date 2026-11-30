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


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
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


def _eff_ratio(closes: deque[float], ln: int) -> float:
    if len(closes) <= ln:
        return 0.0
    cl = list(closes)
    dm = abs(cl[-1] - cl[-1 - ln])
    vm = sum(abs(cl[i] - cl[i - 1]) for i in range(len(cl) - ln, len(cl)))
    return 0.0 if vm == 0 else dm / vm


def _pivot_low(lows: list[float], left: int) -> float | None:
    if len(lows) < left + 1:
        return None
    cur = lows[-1]
    for i in range(2, left + 2):
        if lows[-i] <= cur:
            return None
    return cur


def _pivot_high(highs: list[float], left: int) -> float | None:
    if len(highs) < left + 1:
        return None
    cur = highs[-1]
    for i in range(2, left + 2):
        if highs[-i] >= cur:
            return None
    return cur


class _FluxEngine:
    def __init__(self, base: int, aggr: float) -> None:
        self.base = base
        self.aggr = aggr
        self._closes: deque[float] = deque(maxlen=base * 3)
        self._rets: deque[float] = deque(maxlen=base * 3)
        self._score_hist: deque[float] = deque(maxlen=base * 3)
        self._trend = _Ema(max(8, int(base * (0.55 + 0.25 * aggr))))
        self._smooth = _Ema(max(3, int(9 - 6 * aggr)))
        self._pc: float | None = None
        self._prev_ema: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, float | None, float | None]:
        if self._pc is not None and self._pc > 0:
            self._rets.append(math.log(c / self._pc))
        self._pc = c
        self._closes.append(c)
        ohlc4 = c
        ema_t = self._trend.update(ohlc4)
        if ema_t is None or len(self._rets) < 8:
            return None, None, None
        slope = ema_t - (self._prev_ema if self._prev_ema is not None else ema_t)
        self._prev_ema = ema_t
        sig = stdev_tail(list(self._rets), min(len(self._rets), self.base)) or 1e-6
        direction = max(-3.0, min(3.0, slope / sig))
        gate = max(0.0, _eff_ratio(self._closes, min(self.base, len(self._closes) - 1))) ** (1.1 + 0.6 * self.aggr)
        raw = direction * gate
        self._score_hist.append(raw)
        mad = stdev_tail(list(self._score_hist), min(len(self._score_hist), self.base)) or 1e-6
        score0 = raw * (1.0 + 0.8 * self.aggr) / mad
        score = self._smooth.update(max(-4.0, min(4.0, score0)))
        if score is None:
            return None, None, None
        sig_v = stdev_tail(list(self._score_hist), min(len(self._score_hist), max(8, self.base // 2))) or 1e-6
        k = 0.45 + 0.4 * (1.0 - self.aggr)
        th_long = k * sig_v
        th_short = -k * sig_v
        return score, th_long, th_short
STRATEGY_SLUG = "tv-dcat-cd9b8"


class DcatCd9b8Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_len: PositiveInt = 20
    trend_len: PositiveInt = 200
    atr_len: PositiveInt = 14
    trail_mult: PositiveFloat = 2.5
    allow_short: bool = False
    use_trend: bool = True
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 4000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class DcatCd9b8(Strategy):
    def __init__(self, config: DcatCd9b8Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=int(config.entry_len) + 2)
        self._lows: deque[float] = deque(maxlen=int(config.entry_len) + 2)
        self._trend = _Ema(int(config.trend_len))
        self._atr = _Atr(int(config.atr_len))
        self._trail_dist: float | None = None
        self._trail_stop: float | None = None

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
        self._highs.append(h)
        self._lows.append(l)
        ema = self._trend.update(c)
        atr = self._atr.update(h, l, c)
        if ema is None or atr is None or len(self._highs) < int(self.config.entry_len) + 1:
            return
        prior_h = list(self._highs)[-int(self.config.entry_len) - 1 : -1]
        prior_l = list(self._lows)[-int(self.config.entry_len) - 1 : -1]
        upper = max(prior_h)
        lower = min(prior_l)
        trend_up = (not self.config.use_trend) or c > ema
        trend_dn = (not self.config.use_trend) or c < ema
        sl_dist = atr * float(self.config.trail_mult)
        long_sig = c > upper and trend_up
        short_sig = self.config.allow_short and c < lower and trend_dn
        if self.portfolio.is_net_long(iid):
            if self._trail_dist is None:
                self._trail_dist = sl_dist
                self._trail_stop = c - self._trail_dist
            else:
                self._trail_stop = max(self._trail_stop or c, h - float(self._trail_dist))
            if l <= float(self._trail_stop):
                self.close_all_positions(iid, reduce_only=True)
                self._trail_dist = self._trail_stop = None
        elif self.portfolio.is_net_short(iid):
            if self._trail_dist is None:
                self._trail_dist = sl_dist
                self._trail_stop = c + self._trail_dist
            else:
                self._trail_stop = min(self._trail_stop or c, l + float(self._trail_dist))
            if h >= float(self._trail_stop):
                self.close_all_positions(iid, reduce_only=True)
                self._trail_dist = self._trail_stop = None
        else:
            self._trail_dist = self._trail_stop = None
        if long_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._trail_dist = sl_dist
            self._trail_stop = c - sl_dist
        elif short_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._trail_dist = sl_dist
            self._trail_stop = c + sl_dist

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
