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
STRATEGY_SLUG = "tv-stoch-hsh-7f45a"


class StochHsh7f45aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_len: PositiveInt = 16
    smooth_k: PositiveInt = 7
    smooth_d: PositiveInt = 3
    ob: PositiveFloat = 70.0
    os: PositiveFloat = 25.0
    stop_pct: PositiveFloat = 2.2
    take_pct: PositiveFloat = 7.0
    cooldown_bars: PositiveInt = 3
    use_cooldown: bool = True
    exit_on_extreme: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StochHsh7f45a(Strategy):
    def __init__(self, config: StochHsh7f45aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._raw_k: list[float] = []
        self._k_smooth: list[float] = []
        self._d_hist: list[float] = []
        self._pk = self._pd = None
        self._entry: float | None = None
        self._last_exit_bar = -9999
        self._bar_i = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _stoch_kd(self, c: float) -> tuple[float | None, float | None]:
        raw = stoch_raw(self._highs, self._lows, c, int(self.config.stoch_len))
        if raw is None:
            return None, None
        self._raw_k.append(raw)
        k = sma_tail(self._raw_k, int(self.config.smooth_k))
        if k is None:
            return None, None
        self._k_smooth.append(k)
        d = sma_tail(self._k_smooth, int(self.config.smooth_d))
        return k, d

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._bar_i += 1
        k, d = self._stoch_kd(c)
        if k is None or d is None:
            return
        pk, pd = self._pk, self._pd
        self._pk, self._pd = k, d
        if pk is None:
            return
        cool_ok = (not self.config.use_cooldown) or (self._bar_i - self._last_exit_bar >= int(self.config.cooldown_bars))
        long_c = crossed_over(pk, pd, k, d) and k < float(self.config.os) and cool_ok
        short_c = crossed_under(pk, pd, k, d) and k > float(self.config.ob) and cool_ok
        flat = (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        if self._entry and self.portfolio.is_net_long(iid):
            if c <= self._entry * (1 - float(self.config.stop_pct) / 100) or c >= self._entry * (1 + float(self.config.take_pct) / 100):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._last_exit_bar = self._bar_i
        if self._entry and self.portfolio.is_net_short(iid):
            if c >= self._entry * (1 + float(self.config.stop_pct) / 100) or c <= self._entry * (1 - float(self.config.take_pct) / 100):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._last_exit_bar = self._bar_i
        if self.config.exit_on_extreme:
            if self.portfolio.is_net_long(iid) and k > float(self.config.ob):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._last_exit_bar = self._bar_i
            if self.portfolio.is_net_short(iid) and k < float(self.config.os):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._last_exit_bar = self._bar_i
        if long_c and flat:
            self._open(c, OrderSide.BUY)
            self._entry = c
        if short_c and flat:
            self._open(c, OrderSide.SELL)
            self._entry = c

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
