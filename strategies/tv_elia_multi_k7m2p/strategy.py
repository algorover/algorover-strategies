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
STRATEGY_SLUG = "tv-elia-multi-k7m2p"


class EliaMultiK7m2pConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trigger_in: PositiveInt = 6
    trigger_out: PositiveInt = 3
    ema_len: PositiveInt = 80
    occ_len: PositiveInt = 15
    rsi_len: PositiveInt = 2
    stoch_k_len: PositiveInt = 11
    stoch_smooth: PositiveInt = 3
    bb_len: PositiveInt = 10
    bb_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class EliaMultiK7m2p(Strategy):
    def __init__(self, config: EliaMultiK7m2pConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema_len))
        self._macd = _Macd()
        self._occ_fast = _Ema(int(config.occ_len))
        self._occ_slow = _Ema(int(config.occ_len))
        self._rsi = _Rsi(int(config.rsi_len))
        self._stoch = _StochK(int(config.stoch_k_len))
        self._stoch_sma = _SmaBuf(int(config.stoch_smooth))
        self._bb_sma = _SmaBuf(int(config.bb_len))
        self._bb_sd = _Stdev(int(config.bb_len))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _trigger(self, c: float, o: float, h: float, l: float) -> float | None:
        ema = self._ema.update(c)
        macd = self._macd.update(c)
        oc = self._occ_fast.update(c)
        oo = self._occ_slow.update(o)
        rsi = self._rsi.update(c)
        sk = self._stoch.update(h, l, c)
        stoch_s = self._stoch_sma.update(sk) if sk is not None else None
        basis = self._bb_sma.update(c)
        sd = self._bb_sd.update(c)
        if None in (ema, macd, oc, oo, rsi, stoch_s, basis, sd):
            return None
        macd_line, signal_line, _ = macd
        occ = oc - oo
        upper = basis + float(self.config.bb_mult) * sd
        lower = basis - float(self.config.bb_mult) * sd
        emavar = 3.0 if c > ema else -3.0
        macdvar = 3.0 if macd_line > signal_line else -3.0
        occvar = 3.0 if occ > 0 else -3.0
        if rsi < 20:
            rsivar = 2.0
        elif rsi > 50 and rsi < 80:
            rsivar = 1.0
        elif rsi > 80:
            rsivar = -2.0
        elif rsi < 50 and rsi > 20:
            rsivar = -1.0
        else:
            rsivar = 0.0
        if stoch_s < 20:
            stochvar = 2.0
        elif stoch_s > 80:
            stochvar = -2.0
        else:
            stochvar = 0.0
        if c < lower:
            bbvar = 2.0
        elif c > upper:
            bbvar = -2.0
        else:
            bbvar = 0.0
        return emavar + macdvar + occvar + rsivar + stochvar + bbvar

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        tr = self._trigger(c, o, h, l)
        if tr is None:
            return
        tin = float(self.config.trigger_in)
        tout = float(self.config.trigger_out)
        long_on = tr >= tin
        short_on = tr <= -tin
        close_long = tr < tout
        close_short = tr > -tout
        if close_long and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if close_short and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        if long_on:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if short_on:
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
