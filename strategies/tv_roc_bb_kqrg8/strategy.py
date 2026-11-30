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


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


def double_wma_smooth(values: list[float], long_len: int, short_len: int) -> float | None:
    if len(values) < long_len + short_len:
        return None
    inner: list[float] = []
    for i in range(short_len - 1, len(values)):
        chunk = values[i - long_len + 1 : i + 1]
        if len(chunk) < long_len:
            continue
        inner.append(sum((j + 1) * chunk[-(j + 1)] for j in range(long_len)) / (long_len * (long_len + 1) / 2.0))
    return wma_tail(inner, short_len)


def stoch_raw(highs: list[float], lows: list[float], c: float, n: int) -> float | None:
    if len(highs) < n:
        return None
    hh, ll = max(highs[-n:]), min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (c - ll) / (hh - ll)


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


class _AtrRma:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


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


class _MacdSig:
    def __init__(self) -> None:
        self._fast = _Ema(12)
        self._slow = _Ema(26)
        self._sig = _Ema(9)
        self.line: float | None = None
        self.sig: float | None = None
        self.prev_line: float | None = None
        self.prev_sig: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        ef = self._fast.update(c)
        es = self._slow.update(c)
        if ef is None or es is None:
            return None, None
        self.prev_line = self.line
        self.line = ef - es
        sig_out = self._sig.update(self.line)
        if sig_out is None:
            return None, None
        self.prev_sig = self.sig
        self.sig = sig_out
        return self.line, self.sig


def linreg_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    ys = values[-length:]
    xs = list(range(length))
    x_mean = sum(xs) / length
    y_mean = sum(ys) / length
    num = sum((xs[i] - x_mean) * (ys[i] - y_mean) for i in range(length))
    den = sum((x - x_mean) ** 2 for x in xs) or 1.0
    slope = num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1)
STRATEGY_SLUG = "tv-roc-bb-kqrg8"

class RocBbKqrg8Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 60
    roc_len: PositiveInt = 9
    roc_mult: PositiveFloat = 2.0
    mfi_len: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class RocBbKqrg8(Strategy):
    def __init__(self, config: RocBbKqrg8Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._cs: list[float] = []
        self._vs: list[float] = []
        self._roc_hist: list[float] = []
        self._mf_hist: list[float] = []
        self._chk = 0
        self._prev_roc: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _mfi(self) -> float | None:
        n = int(self.config.mfi_len)
        if len(self._cs) < n + 1:
            return None
        up = 0.0
        dn = 0.0
        for i in range(-n, 0):
            chg = self._cs[i] - self._cs[i - 1]
            src = self._cs[i]
            vol = self._vs[i]
            if chg > 0:
                up += vol * src
            elif chg < 0:
                dn += vol * src
        if dn == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + up / dn)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        v = bar.volume.as_double()
        self._cs.append(c)
        self._vs.append(v)
        n = int(self.config.roc_len)
        if len(self._cs) <= n:
            return
        roc = 100.0 * (c - self._cs[-1 - n]) / self._cs[-1 - n]
        self._roc_hist.append(roc)
        basis = sma_tail(self._roc_hist, n)
        dev = float(self.config.roc_mult) * (stdev_tail(self._roc_hist, n) or 0.0)
        if basis is None:
            return
        upper, lower = basis + dev, basis - dev
        mf = self._mfi()
        if mf is None:
            return
        self._mf_hist.append(mf)
        bb_basis = sma_tail(self._mf_hist, int(self.config.mfi_len))
        bb_dev = float(self.config.roc_mult) * (stdev_tail(self._mf_hist, int(self.config.mfi_len)) or 0.0)
        if bb_basis is None:
            return
        u1, l1 = bb_basis + bb_dev, bb_basis - bb_dev
        prev_chk = self._chk
        chk = -1 if mf > u1 else (1 if mf < l1 else 0)
        if prev_chk < 0 and chk <= 0:
            chk = prev_chk - 1
        elif prev_chk > 0 and chk >= 0:
            chk = prev_chk + 1
        if chk > 10 or chk < -10:
            chk = 0
        self._chk = chk
        pro, pl, pu = self._prev_roc, self._prev_lower, self._prev_upper
        self._prev_roc, self._prev_lower, self._prev_upper = roc, lower, upper
        if pro is not None and pl is not None and pu is not None:
            if pro <= pl and roc > lower and chk > 0:
                if self.portfolio.is_net_short(iid):
                    self.close_all_positions(iid)
                if not self.portfolio.is_net_long(iid):
                    self._open(c, OrderSide.BUY)
            if pro >= pu and roc < upper and chk < 0:
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid)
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
