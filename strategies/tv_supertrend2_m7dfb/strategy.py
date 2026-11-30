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


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 0
        self._ready = False

    def update(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        if not self._ready:
            self.trend = 1 if c >= c else -1
            self.trend = 1
            self.psar = l
            self.ep = h
            self._ready = True
            return self.psar, self.trend
        prev_psar = self.psar
        prev_trend = self.trend
        if prev_trend == 1:
            self.psar = min(prev_psar + self.af * (self.ep - prev_psar), l, l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev_psar - self.af * (prev_psar - self.ep), h, h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar, self.trend


def linreg_tail(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    n = length
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


class _Laguerre:
    def __init__(self, alpha: float) -> None:
        self.gamma = 1.0 - alpha
        self.l0 = self.l1 = self.l2 = self.l3 = 0.0

    def update(self, close: float) -> float:
        g = self.gamma
        l0 = (1 - g) * close + g * self.l0
        l1 = -g * l0 + self.l0 + g * self.l1
        l2 = -g * l1 + self.l1 + g * self.l2
        l3 = -g * l2 + self.l2 + g * self.l3
        cu = (l0 - l1 if l0 > l1 else 0) + (l1 - l2 if l1 > l2 else 0) + (l2 - l3 if l2 > l3 else 0)
        cd = (l1 - l0 if l0 < l1 else 0) + (l2 - l1 if l1 < l2 else 0) + (l3 - l2 if l2 < l3 else 0)
        temp = cu + cd
        larsi = 0.0 if temp == 0 else 100.0 * cu / temp
        self.l0, self.l1, self.l2, self.l3 = l0, l1, l2, l3
        return larsi


def adx_update(
    highs: deque[float],
    lows: deque[float],
    dilen: int,
    adxlen: int,
    rma_p: _Rma,
    rma_m: _Rma,
    rma_tr: _Rma,
    rma_adx: _Rma,
) -> float | None:
    if len(highs) < 2:
        return None
    h, l = highs[-1], lows[-1]
    ph, pl = highs[-2], lows[-2]
    up = h - ph
    down = pl - l
    plus_dm = up if up > down and up > 0 else 0.0
    minus_dm = down if down > up and down > 0 else 0.0
    tr = max(h - l, abs(h - ph), abs(l - pl))
    tr_v = rma_tr.update(tr)
    p_v = rma_p.update(plus_dm)
    m_v = rma_m.update(minus_dm)
    if tr_v is None or p_v is None or m_v is None:
        return None
    plus = 100.0 * p_v / tr_v if tr_v else 0.0
    minus = 100.0 * m_v / tr_v if tr_v else 0.0
    s = plus + minus
    dx = 100.0 * abs(plus - minus) / (s if s else 1.0)
    return rma_adx.update(dx)


def tema_from_closes(closes: deque[float], length: int) -> float | None:
    if len(closes) < length * 3:
        return None
    values = list(closes)
    e1 = e2 = e3 = None
    for c in values:
        e1 = ema_step(e1, c, length)
    for c in values:
        if e1 is None:
            return None
        e2 = ema_step(e2, e1, length)
    for c in values:
        if e2 is None:
            return None
        e3 = ema_step(e3, e2, length)
    if e1 is None or e2 is None or e3 is None:
        return None
    return 3.0 * (e1 - e2) + e3


def hull_ma(closes: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sq = max(1, int(round(length**0.5)))
    w1 = list(closes)[-half:] if len(closes) >= half else None
    w2 = list(closes)[-length:] if len(closes) >= length else None
    if w1 is None or w2 is None:
        return None
    wma1 = sum(w * i for i, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
    wma2 = sum(w * i for i, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
    raw = 2 * wma1 - wma2
    buf: deque[float] = deque(maxlen=sq + 2)
    buf.append(raw)
    if len(buf) < sq:
        return None
    window = list(buf)[-sq:]
    return sum(w * i for i, w in enumerate(window, 1)) / (sq * (sq + 1) / 2)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._n = 0

    def update(self, x: float) -> float | None:
        self._n += 1
        if self.v is None:
            if self._n < self.length:
                return None
            return x
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v

STRATEGY_SLUG = "tv-supertrend2-m7dfb"


class Supertrend2M7dfbConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_len: PositiveInt = 1
    atr_mult: PositiveFloat = 2.618
    atr_rma_len: PositiveInt = 14
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Supertrend2M7dfb(Strategy):
    def __init__(self, config: Supertrend2M7dfbConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(int(config.atr_len))
        self._atr_rma = _Rma(int(config.atr_rma_len))
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._dir = 1
        self._prev_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        hl2 = (h + l) / 2.0
        atr_raw = self._atr.update(h, l, c)
        if atr_raw is None or self._prev_close is None:
            self._prev_close = c
            return
        atr_scaled = float(self.config.atr_mult) * atr_raw
        atr_r = self._atr_rma.update(atr_scaled)
        if atr_r is None:
            self._prev_close = c
            return
        long_stop = hl2 - atr_r
        short_stop = hl2 + atr_r
        l_prev = self._long_stop if self._long_stop is not None else long_stop
        s_prev = self._short_stop if self._short_stop is not None else short_stop
        if self._prev_close > l_prev:
            long_stop = max(long_stop, l_prev)
        if self._prev_close < s_prev:
            short_stop = min(short_stop, s_prev)
        prev_dir = self._dir
        if self._dir == -1 and c > s_prev:
            self._dir = 1
        elif self._dir == 1 and c < l_prev:
            self._dir = -1
        long_line = long_stop if self._dir == 1 else None
        short_line = short_stop if self._dir != 1 else None
        iid = self.config.instrument_id
        if self._dir == 1 and long_line is not None and c > long_line and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        if self._dir == 1 and long_line is not None and c > long_line and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if self._dir == -1 and short_line is not None and c < short_line and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        if self._dir == -1 and short_line is not None and c < short_line and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        self._long_stop, self._short_stop, self._prev_close = long_stop, short_stop, c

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
