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
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def ema_step(prev: float | None, x: float, n: int) -> float | None:
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._atr: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        tr = max(h - l, abs(h - self._prev), abs(l - self._prev))
        self._prev = c
        if self._atr is None:
            self._atr = tr
            return None
        a = 2.0 / (self.n + 1.0)
        self._atr = a * tr + (1.0 - a) * self._atr
        return self._atr


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._avg_g = self._avg_l = 0.0
        self._warm = 0
        self.v: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if self._warm < self.n:
            self._avg_g += g
            self._avg_l += l
            self._warm += 1
            if self._warm < self.n:
                return None
            self._avg_g /= self.n
            self._avg_l /= self.n
        else:
            self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
            self._avg_l = (self._avg_l * (self.n - 1) + l) / self.n
        if self._avg_l == 0:
            self.v = 100.0
        else:
            rs = self._avg_g / self._avg_l
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def vzo_step(prev_vd: float | None, prev_tv: float | None, c: float, pc: float, v: float, length: int):
    vd = v if c > pc else -v if c < pc else 0.0
    vd_ema = ema_step(prev_vd, vd, length)
    tv_ema = ema_step(prev_tv, v, length)
    if vd_ema is None or tv_ema is None or tv_ema == 0:
        return prev_vd, prev_tv, None
    return vd_ema, tv_ema, 100.0 * vd_ema / tv_ema
STRATEGY_SLUG = "tv-wt-zx-de08c"

class WtZxDe08cConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wt_ch: PositiveInt = 9
    wt_avg: PositiveInt = 27
    wt_ma: PositiveInt = 3
    ema_len: PositiveInt = 200
    trend_filter: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.02
    max_total_exposure_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0


class WtZxDe08c(Strategy):
    def __init__(self, config: WtZxDe08cConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._esa = self._de = self._wt1 = None
        self._wt1_hist: deque[float] = deque(maxlen=8)
        self._pwt1 = None
        self._ema = _Ema(int(config.ema_len))
        self._entry_side: str | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _wt(self, src: float) -> tuple[float | None, float | None]:
        n1, n2, n3 = int(self.config.wt_ch), int(self.config.wt_avg), int(self.config.wt_ma)
        self._esa = ema_step(self._esa, src, n1)
        if self._esa is None:
            return None, None
        self._de = ema_step(self._de, abs(src - self._esa), n1)
        if self._de is None or self._de == 0:
            return None, None
        ci = (src - self._esa) / (0.015 * self._de)
        self._wt1 = ema_step(self._wt1, ci, n2)
        if self._wt1 is None:
            return None, None
        self._wt1_hist.append(self._wt1)
        wt2 = sma_tail(list(self._wt1_hist), n3)
        return self._wt1, wt2

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        src = (h + l + c) / 3.0
        ema = self._ema.update(c)
        wt1, wt2 = self._wt(src)
        if wt1 is None or wt2 is None or self._pwt1 is None or ema is None:
            self._pwt1 = wt1
            return
        long_sig = crossed_over(self._pwt1, 0.0, wt1, 0.0)
        short_sig = crossed_under(self._pwt1, 0.0, wt1, 0.0)
        long_ok = not bool(self.config.trend_filter) or c > ema
        short_ok = not bool(self.config.trend_filter) or c < ema
        wt_cross = (self._pwt1 - wt2) * (wt1 - wt2) <= 0
        sell_circle = wt_cross and wt1 > wt2 and wt1 > 60 and wt2 > 60
        buy_circle = wt_cross and wt1 < wt2 and wt1 < -60 and wt2 < -60
        if long_sig and long_ok:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._entry_side = "long"
        elif short_sig and short_ok:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
                self._entry_side = "short"
        elif long_sig and not long_ok and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_side = None
        elif short_sig and not short_ok and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry_side = None
        elif self.portfolio.is_net_long(iid) and sell_circle and not long_sig:
            self.close_all_positions(iid, reduce_only=True)
            self._entry_side = None
        elif self.portfolio.is_net_short(iid) and buy_circle and not short_sig:
            self.close_all_positions(iid, reduce_only=True)
            self._entry_side = None
        self._pwt1 = wt1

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
