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


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def hma_close(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_tail([2.0 * w_half - w_full], sqrt_l)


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._avg_gain = _Rma(length)
        self._avg_loss = _Rma(length)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._avg_gain.update(max(ch, 0.0))
        l = self._avg_loss.update(max(-ch, 0.0))
        if g is None or l is None:
            return None
        if l == 0:
            return 100.0
        rs = g / l
        return 100.0 - 100.0 / (1.0 + rs)


class _Supertrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self.factor = factor
        self._atr = _AtrRma(atr_len)
        self._up: float | None = None
        self._dn: float | None = None
        self.dir = 1

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int]:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None, self.dir
        hl2 = (h + l) / 2.0
        up = hl2 - self.factor * atr
        dn = hl2 + self.factor * atr
        if self._up is not None and self._dn is not None:
            up = max(up, self._up) if c > self._up else up
            dn = min(dn, self._dn) if c < self._dn else dn
        prev_dir = self.dir
        if prev_dir == -1:
            self.dir = 1 if c > dn else -1
        else:
            self.dir = -1 if c < up else 1
        self._up, self._dn = up, dn
        st = dn if self.dir == -1 else up
        return st, self.dir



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
STRATEGY_SLUG = "tv-m15-scp-7c2fc"


class M15Scp7c2fcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_mult: PositiveFloat = 0.7
    st_len: PositiveInt = 10
    rsi_len: PositiveInt = 14
    rsi_long_max: PositiveFloat = 60.0
    rsi_short_min: PositiveFloat = 40.0
    stop_pct: PositiveFloat = 0.0125
    trail_pct: PositiveFloat = 0.0075
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class M15Scp7c2fc(Strategy):
    def __init__(self, config: M15Scp7c2fcConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._st = _Supertrend(float(config.st_mult), int(config.st_len))
        self._rsi = _Rsi(int(config.rsi_len))
        self._prev_dir = 1
        self._vols: list[float] = []
        self._entry: float | None = None
        self._trail: float | None = None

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
        v = bar.volume.as_double()
        self._vols.append(v)
        vm = sma_tail(self._vols, 20)
        _, d = self._st.update(h, l, c)
        rsi = self._rsi.update(c)
        if vm is None or rsi is None:
            self._prev_dir = d
            return
        dir_chg = d - self._prev_dir
        self._prev_dir = d
        vol_ok = v > vm
        ep = self._entry
        if ep is not None:
            if self.portfolio.is_net_long(iid):
                tr = self._trail
                if tr is not None and c > tr:
                    self._trail = max(tr, c * (1.0 - float(self.config.trail_pct)))
                if l <= ep * (1.0 - float(self.config.stop_pct)):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._trail = None
            elif self.portfolio.is_net_short(iid):
                tr = self._trail
                if tr is not None and c < tr:
                    self._trail = min(tr, c * (1.0 + float(self.config.trail_pct)))
                if h >= ep * (1.0 + float(self.config.stop_pct)):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._trail = None
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and vol_ok:
            if dir_chg < 0 and rsi < float(self.config.rsi_long_max):
                self._open(c, OrderSide.BUY)
                self._entry = c
                self._trail = c * (1.0 - float(self.config.trail_pct))
            elif dir_chg > 0 and rsi > float(self.config.rsi_short_min):
                self._open(c, OrderSide.SELL)
                self._entry = c
                self._trail = c * (1.0 + float(self.config.trail_pct))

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
