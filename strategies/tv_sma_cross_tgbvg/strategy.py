from __future__ import annotations
from collections import deque
from datetime import timedelta
from math import sqrt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

def _xover(pa, pb, a, b):
    return pa <= pb and a > b

def _xund(pa, pb, a, b):
    return pa >= pb and a < b

def _ema_step(prev, val, n):
    if prev is None:
        return val
    a = 2.0 / (n + 1.0)
    return a * val + (1.0 - a) * prev

def _sma(vals, n):
    if len(vals) < n:
        return None
    w = list(vals)[-n:]
    return sum(w) / n

def _stdev(vals, n):
    if len(vals) < n:
        return None
    w = list(vals)[-n:]
    m = sum(w) / n
    return sqrt(sum((x - m) ** 2 for x in w) / n)

class _Atr:
    def __init__(self, n):
        self.n = n
        self._tr = deque(maxlen=n)
        self.v = None
        self._pc = None
    def update(self, h, l, c):
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        self._tr.append(tr)
        if len(self._tr) < self.n:
            return None
        if self.v is None:
            self.v = sum(self._tr) / self.n
        else:
            self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v

class _ST:
    def __init__(self, n, f):
        self.n, self.f = n, f
        self.atr = _Atr(n)
        self.dir = 1
        self.pdir = 1
        self.up = self.lo = self.pup = self.plo = 0.0
        self.val = 0.0
    def update(self, h, l, c):
        a = self.atr.update(h, l, c)
        if a is None:
            return
        self.pup, self.plo = self.up, self.lo
        mid = (h + l) / 2.0
        self.up = mid + self.f * a
        self.lo = mid - self.f * a
        if not (self.lo > self.plo or c < self.plo):
            self.lo = self.plo
        if not (self.up < self.pup or c > self.pup):
            self.up = self.pup
        self.pdir = self.dir
        if self.dir == 1 and c > self.up:
            self.dir = -1
        elif self.dir == -1 and c < self.lo:
            self.dir = 1
        self.val = self.lo if self.dir == -1 else self.up

def _knn(history, labels, k, x):
    pairs = sorted((abs(x - history[i]), i) for i in range(len(history)))
    k = min(k, len(pairs))
    ws = wt = 0.0
    for dist, idx in pairs[:k]:
        w = 1.0 / (dist + 1e-6)
        ws += w * labels[idx]
        wt += w
    return 0.0 if wt <= 0 else ws / wt

class _Wma:
    def __init__(self, n):
        self._b = deque(maxlen=n)
    def update(self, x):
        self._b.append(x)
        if len(self._b) < self._b.maxlen:
            return None
        ws = range(1, len(self._b) + 1)
        return sum(v * w for v, w in zip(self._b, ws)) / sum(ws)

class _Ha:
    def __init__(self):
        self.o = self.pc = None
    def update(self, o, h, l, c):
        hc = (o + h + l + c) / 4.0
        ho = (o + c) / 2.0 if self.o is None else (self.o + self.pc) / 2.0
        self.o, self.pc = ho, hc
        return ho, hc
STRATEGY_SLUG = "tv-sma-cross-tgbvg"

class TvSmaCrossTgbvgConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast: PositiveInt = 8
    ma_slow: PositiveInt = 21
    angle_crit: PositiveInt = 7
    angle_lookback: PositiveInt = 2
    cross_lookback: PositiveInt = 15
    atr_period: PositiveInt = 10
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvSmaCrossTgbvg(Strategy):
    def __init__(self, config: TvSmaCrossTgbvgConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes = deque(maxlen=config.ma_slow + config.cross_lookback + 2)
        self._cross_o = deque(maxlen=config.cross_lookback)
        self._cross_u = deque(maxlen=config.cross_lookback)
        self._atr = _Atr(config.atr_period)

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or not self.instrument:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        if len(self._closes) < self.config.ma_slow + 1:
            return
        mf = _sma(self._closes, self.config.ma_fast)
        ms = _sma(self._closes, self.config.ma_slow)
        pmf = _sma(deque(list(self._closes)[:-1], maxlen=len(self._closes)), self.config.ma_fast)
        pms = _sma(deque(list(self._closes)[:-1], maxlen=len(self._closes)), self.config.ma_slow)
        if None in (mf, ms, pmf, pms):
            return
        xo = _xover(pmf, pms, mf, ms)
        xu = _xund(pmf, pms, mf, ms)
        self._cross_o.append(xo)
        self._cross_u.append(xu)
        atr = self._atr.update(h, l, c) or 1e-9
        slow_hist = list(self._closes)[-self.config.ma_slow - 1:-1]
        if len(slow_hist) <= self.config.angle_lookback:
            return
        ang = (180 / 3.141592653589793) * ((ms - slow_hist[-self.config.angle_lookback - 1]) / (atr * self.config.angle_lookback))
        long_s = any(self._cross_o) and ang > float(self.config.angle_crit)
        short_s = any(self._cross_u) and ang < -float(self.config.angle_crit)
        if long_s and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif short_s and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.SELL)

    def _open(self, price: float, side):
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
