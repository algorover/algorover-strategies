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


def utc_hour(bar_ts_ns: int) -> int:
    return datetime.fromtimestamp(bar_ts_ns / 1_000_000_000, tz=timezone.utc).hour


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
        self._seed: list[float] = []

    def update(self, x: float) -> float | None:
        if self.v is None:
            self._seed.append(x)
            if len(self._seed) < self.length:
                return None
            self.v = sum(self._seed) / self.length
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _AtrRma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None
        self._seed: list[float] = []

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self._seed.append(tr)
            if len(self._seed) < self.n:
                return None
            self.v = sum(self._seed) / self.n
            return self.v
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.prev: float | None = None
        self.ag: float | None = None
        self.al: float | None = None
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        g, l = max(d, 0.0), max(-d, 0.0)
        if self.ag is None:
            self.ag, self.al = g, l
            return None
        self.ag = (self.ag * (self.n - 1) + g) / self.n
        self.al = (self.al * (self.n - 1) + l) / self.n
        if self.al == 0:
            self.value = 100.0
        else:
            rs = self.ag / self.al
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _MacdSig:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.sig: float | None = None
        self.hist: float | None = None
        self.prev_hist: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None, float | None]:
        ef = self._fast.update(c)
        es = self._slow.update(c)
        if ef is None or es is None:
            return None, None, None
        self.prev_hist = self.hist
        self.line = ef - es
        sv = self._sig.update(self.line)
        if sv is None:
            return None, None, None
        self.sig = sv
        self.hist = self.line - self.sig
        return self.line, self.sig, self.hist


def bull_bear_value(close: float, open_: float, prev_close: float, prev_open: float, h: float, l: float) -> float:
    if close < open_:
        if prev_close > prev_open:
            return max(close - open_, h - l)
        return h - l
    if close > open_:
        if prev_close > open_:
            return max(prev_close - l, h - close)
        return max(open_ - l, h - close)
    if h - close > close - l:
        if prev_close > open_:
            return max(prev_close - open_, h - l)
        return h - l
    if h - close < close - l:
        if close > open_:
            return max(close - l, h - close)
        return open_ - l
    if close > open_:
        return max(prev_close - open_, h - close) if prev_close > open_ else max(open_ - l, h - close)
    if prev_close < open_:
        return max(open_ - l, h - close)
    return h - l


def bull_bear_value2(close: float, open_: float, prev_close: float, prev_open: float, h: float, l: float) -> float:
    if close < open_:
        if prev_close < prev_open:
            return max(h - prev_close, close - l)
        return max(h - open_, close - l)
    if close > open_:
        if prev_close > open_:
            return h - l
        return max(open_ - prev_close, h - l)
    if h - close > close - l:
        if prev_close < open_:
            return max(h - prev_close, close - l)
        return h - open_
    if h - close < close - l:
        if prev_close > open_:
            return h - l
        return max(open_ - close, h - l)
    if prev_close > open_:
        return max(h - open_, close - l)
    if prev_close < open_:
        return max(open_ - close, h - l)
    return h - l
STRATEGY_SLUG = "tv-cycles-nwjzv"


class CyclesNwjzvConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 5
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    loss_pct: PositiveFloat = 0.02
    profit_pct: PositiveFloat = 0.1
    long_only: bool = False
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class CyclesNwjzv(Strategy):
    def __init__(self, config: CyclesNwjzvConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self._k_hist: list[float] = []
        self._d_hist: list[float] = []
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _raw_k(self, pk: int) -> float | None:
        if len(self._closes) < pk:
            return None
        hh = max(self._highs[-pk:])
        ll = min(self._lows[-pk:])
        c = self._closes[-1]
        if hh == ll:
            return 50.0
        return 100.0 * (c - ll) / (hh - ll)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        pk = int(self.config.period_k)
        rk = self._raw_k(pk)
        if rk is None:
            return
        self._k_hist.append(rk)
        sk = sma_tail(self._k_hist, int(self.config.smooth_k))
        if sk is None:
            return
        k = sk - 50.0
        self._d_hist.append(k)
        d = sma_tail(self._d_hist, int(self.config.smooth_d))
        if d is None or len(self._k_hist) < 4 or len(self._d_hist) < 2:
            return
        k1 = self._k_hist[-1] - 50.0
        k2 = self._k_hist[-2] - 50.0
        k3 = self._k_hist[-3] - 50.0
        d_prev = self._d_hist[-2] if len(self._d_hist) >= 2 else d
        long_c = self.config.long_only and k1 > k2 and k3 >= k2 and d > d_prev
        short_c = (not self.config.long_only) and k1 < k2 and k3 <= k2 and d < d_prev
        if long_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif short_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._entry = c
        ep = self._entry
        if ep is None:
            return
        if self.portfolio.is_net_long(iid) and (c <= ep * (1.0 - float(self.config.loss_pct)) or c >= ep * (1.0 + float(self.config.profit_pct))):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None
        elif self.portfolio.is_net_short(iid) and (c >= ep * (1.0 + float(self.config.loss_pct)) or c <= ep * (1.0 - float(self.config.profit_pct))):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None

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
