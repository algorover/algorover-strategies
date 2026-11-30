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

from collections import deque
import math


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return math.sqrt(var)


def percentrank_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    cur = values[-1]
    window = values[-length:]
    less = sum(1 for x in window if x < cur)
    return 100.0 * less / length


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


class _RsiRma:
    def __init__(self, n: int) -> None:
        self._up = _Rma(n)
        self._dn = _Rma(n)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        up = self._up.update(max(ch, 0.0))
        dn = self._dn.update(max(-ch, 0.0))
        if up is None or dn is None:
            return None
        if dn == 0:
            return 100.0
        if up == 0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + up / dn))


class _HyperPsar:
    def __init__(
        self,
        start_af: float,
        max_af: float,
        base_step: float,
        trail_smooth: float,
        af_smooth: float,
        boost_k: float,
        strength: float,
    ) -> None:
        self.start_af = start_af
        self.max_af = max_af
        self.base_step = base_step
        self.trail_smooth = trail_smooth
        self.af_smooth = af_smooth
        self.boost_k = boost_k
        self.strength = strength
        self.psar: float | None = None
        self.ep: float | None = None
        self.af = start_af
        self.up_trend = False
        self.flipped = False

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float | None, bool]:
        step_dyn = self.base_step + self.boost_k * self.strength
        self.flipped = False
        if self.psar is None:
            self.up_trend = c >= o
            self.ep = h if self.up_trend else l
            self.psar = l if self.up_trend else h
            self.af = self.start_af
            return self.psar, False
        if self.up_trend:
            next_psar = self.psar + self.af * (float(self.ep) - self.psar)
            next_psar = min(next_psar, l, l)
            if c < next_psar:
                self.up_trend = False
                self.psar = float(self.ep)
                self.ep = l
                self.af = self.start_af
                self.flipped = True
            else:
                mid = self.psar + self.trail_smooth * (next_psar - self.psar)
                self.psar = max(self.psar, mid)
                if h > float(self.ep):
                    self.ep = h
                    new_af = min(self.af + step_dyn, self.max_af)
                    self.af = self.af + self.af_smooth * (new_af - self.af)
        else:
            next_psar = self.psar + self.af * (float(self.ep) - self.psar)
            next_psar = max(next_psar, h, h)
            if c > next_psar:
                self.up_trend = True
                self.psar = float(self.ep)
                self.ep = h
                self.af = self.start_af
                self.flipped = True
            else:
                mid = self.psar + self.trail_smooth * (next_psar - self.psar)
                self.psar = min(self.psar, mid)
                if l < float(self.ep):
                    self.ep = l
                    new_af = min(self.af + step_dyn, self.max_af)
                    self.af = self.af + self.af_smooth * (new_af - self.af)
        return self.psar, self.flipped


def _cos_ifm_period(closes: list[float], adaptive_range: int = 50) -> int:
    if len(closes) < 10:
        return 20
    v1 = closes[-1] - closes[-8] if len(closes) >= 8 else 0.0
    s2 = 0.2 * (v1 + v1) * (v1 + v1)
    s3 = 0.0
    delta_c = 0.1
    inst_c = 20.0
    len_c = 20.0
    for i in range(min(adaptive_range, len(closes) - 8)):
        idx = -(i + 1)
        if abs(idx) >= len(closes) - 1:
            break
        v1i = closes[idx] - closes[idx - 7]
        s2 = 0.2 * (v1i + v1i) * (v1i + v1i) + 0.8 * s2
        s3 = 0.2 * (v1i - v1i) * (v1i - v1i) + 0.8 * s3
        if s2 != 0 and s3 != 0:
            v2 = math.sqrt(abs(s3 / s2))
            delta_c = 2 * math.atan(v2)
    len_c = 0.25 * inst_c + 0.75 * len_c
    period = max(2, int(round(len_c)))
    return period if period > 0 else 20
STRATEGY_SLUG = "tv-larry-will-e13fc"


class LarryWillE13fcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_len: PositiveInt = 9
    ema_len: PositiveInt = 21
    take_profit_pct: PositiveFloat = 0.15
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class LarryWillE13fc(Strategy):
    def __init__(self, config: LarryWillE13fcConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._sma_hist: deque[float] = deque(maxlen=4)
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _sma(self, n: int) -> float | None:
        return sma_tail(self._closes, n)

    def _ema(self, n: int) -> float | None:
        if len(self._closes) < n:
            return None
        ema: float | None = None
        for c in self._closes:
            ema = ema_step(ema, c, n)
        return ema

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        self._closes.append(c)
        mm_short = self._sma(int(self.config.sma_len))
        mm_inter = self._ema(int(self.config.ema_len))
        if mm_short is None or mm_inter is None or len(self._sma_hist) < 2:
            if mm_short is not None:
                self._sma_hist.append(mm_short)
            self._prev_high, self._prev_low = h, l
            return
        mm_1 = self._sma_hist[-1]
        mm_2 = self._sma_hist[-2]
        tendencia_alta = (
            mm_2 > mm_1
            and mm_short > mm_1
            and c > self._prev_high
            and c > mm_short
            and mm_short > mm_inter
        )
        tendencia_baixa = (
            mm_2 < mm_1
            and mm_short < mm_1
            and c > self._prev_low
            and c < mm_short
            and mm_short < mm_inter
        )
        self._sma_hist.append(mm_short)
        if tendencia_alta and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.BUY)
                self._entry = c
        elif tendencia_baixa and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.SELL)
                self._entry = c
        if self._entry is None:
            self._prev_high, self._prev_low = h, l
            return
        ep = self._entry
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if self.portfolio.is_net_short(iid):
            gain_p = ep - ep * tp
            stop_p = ep + ep * sl
            if c < gain_p or c > stop_p or h > mm_1:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        elif self.portfolio.is_net_long(iid):
            gain_p = ep + ep * tp
            stop_p = ep - ep * sl
            if c > gain_p or c < stop_p or l < mm_1:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        self._prev_high, self._prev_low = h, l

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
