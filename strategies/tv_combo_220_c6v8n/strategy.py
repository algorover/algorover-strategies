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

from datetime import datetime, timezone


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


class _SmaBuf:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        return sum(self._buf) / self.length


class _Stdev:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        w = list(self._buf)
        m = sum(w) / len(w)
        return sqrt(sum((v - m) ** 2 for v in w) / len(w))


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self.prev: float | None = None
        self.ag: float | None = None
        self.al: float | None = None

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
        self.ag = (self.ag * (self.length - 1) + g) / self.length
        self.al = (self.al * (self.length - 1) + l) / self.length
        if self.al == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self.ag / self.al)


class _StochK:
    def __init__(self, length: int) -> None:
        self.length = length
        self._hs: deque[float] = deque(maxlen=length)
        self._ls: deque[float] = deque(maxlen=length)
        self._cs: deque[float] = deque(maxlen=length)

    def update(self, h: float, l: float, c: float) -> float | None:
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        if len(self._cs) < self.length:
            return None
        hh = max(self._hs)
        ll = min(self._ls)
        if hh == ll:
            return 50.0
        return 100.0 * (c - ll) / (hh - ll)


class _Macd:
    def __init__(self) -> None:
        self.fast = _Ema(12)
        self.slow = _Ema(26)
        self.sig = _Ema(9)

    def update(self, c: float) -> tuple[float, float, float] | None:
        f = self.fast.update(c)
        s = self.slow.update(c)
        if f is None or s is None:
            return None
        macd = f - s
        sig = self.sig.update(macd)
        if sig is None:
            return None
        return macd, sig, macd - sig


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


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    n = len(window)
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


def smooth4(series: list[float]) -> float | None:
    if len(series) < 4:
        return None
    a, b, c, d = series[-4], series[-3], series[-2], series[-1]
    return (a + 2 * b + 2 * c + d) / 6.0


class _MaTrend:
    def __init__(self, length: int, exponential: bool) -> None:
        self.length = length
        self.exp = exponential
        self._sma = _SmaBuf(length)
        self.v: float | None = None

    def update(self, src: float) -> float | None:
        if not self.exp:
            return self._sma.update(src)
        e = self._sma.update(src)
        if e is None:
            return None
        if self.v is None:
            self.v = e
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * src + (1.0 - alpha) * self.v
        return self.v
STRATEGY_SLUG = "tv-combo-220-c6v8n"


class Combo220C6v8nConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema20_len: PositiveInt = 14
    look_back: PositiveInt = 20
    use_pct: bool = False
    sma_len: PositiveInt = 16
    reverse: bool = False
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Combo220C6v8n(Strategy):
    def __init__(self, config: Combo220C6v8nConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema20_len))
        self._ema_pos = 0.0
        self._hl_pos = 0.0
        self._prev_h: float | None = None
        self._prev_l: float | None = None
        self._prev_c: float | None = None
        self._abs_hist: deque[float] = deque(maxlen=64)
        self._sma_track: deque[float] = deque(maxlen=64)
        self._hl_sma = _SmaBuf(int(config.sma_len))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _ema20_pos(self, h: float, l: float, c: float) -> float:
        xxa = self._ema.update(c)
        if xxa is None or self._prev_h is None or self._prev_l is None or self._prev_c is None:
            return self._ema_pos
        nhh = max(h, self._prev_h)
        nll = min(l, self._prev_l)
        nxs = nll if nll > xxa or nhh < xxa else nhh
        if nxs > self._prev_c:
            self._ema_pos = -1.0
        elif nxs < self._prev_c:
            self._ema_pos = 1.0
        return self._ema_pos

    def _hlch_pos(self, h: float, l: float, c: float) -> float:
        if c == 0:
            return self._hl_pos
        x_price = (h - l) / c
        x_hl = h - l
        x1 = x_price * 100.0 if self.config.use_pct else x_hl
        abs_x1 = abs(x1)
        self._abs_hist.append(abs_x1)
        sma_abs = self._hl_sma.update(abs_x1)
        lb = int(self.config.look_back)
        if sma_abs is None or len(self._abs_hist) <= lb:
            return self._hl_pos
        self._sma_track.append(sma_abs)
        if len(self._sma_track) <= lb:
            return self._hl_pos
        ref = list(self._sma_track)[-lb - 1]
        if ref > abs_x1:
            self._hl_pos = 1.0
        elif ref < abs_x1:
            self._hl_pos = -1.0
        return self._hl_pos

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        epos = self._ema20_pos(h, l, c)
        hpos = self._hlch_pos(h, l, c)
        self._prev_h, self._prev_l, self._prev_c = h, l, c
        pos = 1 if epos == 1.0 and hpos == 1.0 else (-1 if epos == -1.0 and hpos == -1.0 else 0)
        if self.config.reverse:
            pos = {-1: 1, 1: -1}.get(pos, pos)
        if pos == 0:
            if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self.close_all_positions(iid, reduce_only=True)
            return
        if pos == 1:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if pos == -1:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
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
