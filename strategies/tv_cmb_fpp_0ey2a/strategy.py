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
from datetime import datetime, timezone


def stoch_hlc(
    closes: deque[float], highs: deque[float], lows: deque[float], length: int
) -> float | None:
    if len(closes) < length:
        return None
    hc = list(highs)[-length:]
    lc = list(lows)[-length:]
    cc = closes[-1]
    hh, ll = max(hc), min(lc)
    if hh == ll:
        return 50.0
    return 100.0 * (cc - ll) / (hh - ll)


def stoch_of_rsi(rsi_vals: deque[float], length: int) -> float | None:
    if len(rsi_vals) < length:
        return None
    window = list(rsi_vals)[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 50.0
    return 100.0 * (window[-1] - lo) / (hi - lo)


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value


class _RsiLen:
    def __init__(self, length: int) -> None:
        self.n = length
        self._prev: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        d = c - self._prev
        self._prev = c
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self._avg_gain is None:
            self._avg_gain, self._avg_loss = gain, loss
            return None
        self._avg_gain = (self._avg_gain * (self.n - 1) + gain) / self.n
        self._avg_loss = (self._avg_loss * (self.n - 1) + loss) / self.n
        if self._avg_loss == 0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)


class _ThreeLineBreak:
    def __init__(self) -> None:
        self.xtrend = 1
        self.xu = 0.0
        self.xu1 = 0.0
        self.xu2 = 0.0
        self.xu3 = 0.0
        self._ready = False

    def update(self, close: float) -> int:
        if not self._ready:
            self.xu = self.xu1 = self.xu2 = self.xu3 = close
            self._ready = True
            return self.xtrend
        pt, pxu, pxu1, pxu2, pxu3 = (
            self.xtrend,
            self.xu,
            self.xu1,
            self.xu2,
            self.xu3,
        )
        if pt == 1:
            if close > pxu:
                xu3, xu2, xu1, xu = pxu2, pxu1, pxu, close
                xtrend = 1
            elif close < pxu3:
                xu3 = xu2 = xu1 = pxu1
                xu = close
                xtrend = -1
            else:
                xtrend = 1
                xu, xu1, xu2, xu3 = pxu, pxu1, pxu2, pxu3
        else:
            if close > pxu3:
                xu3 = xu2 = xu1 = pxu1
                xu = close
                xtrend = 1
            elif close < pxu:
                xu3, xu2, xu1, xu = pxu2, pxu1, pxu, close
                xtrend = -1
            else:
                xtrend = -1
                xu, xu1, xu2, xu3 = pxu, pxu1, pxu2, pxu3
        self.xtrend, self.xu, self.xu1, self.xu2, self.xu3 = xtrend, xu, xu1, xu2, xu3
        return xtrend
STRATEGY_SLUG = "tv-cmb-fpp-0ey2a"

class CmbFpp0ey2aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rev_length: PositiveInt = 15
    k_smooth: PositiveInt = 1
    d_length: PositiveInt = 3
    rev_level: PositiveFloat = 50.0
    trade_reverse: bool = False
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class CmbFpp0ey2a(Strategy):
    def __init__(self, config: CmbFpp0ey2aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._ks: deque[float] = deque(maxlen=8)
        self._rev_pos: int = 0
        self._fpp_pos: int = 0
        self._prev_d_high: float | None = None
        self._prev_d_low: float | None = None
        self._prev_d_close: float | None = None
        self._day_key = None
        self._d_h = 0.0
        self._d_l = 0.0
        self._d_c = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        n = int(self.config.rev_length)
        if len(self._closes) < n + 3:
            return
        raw_k = stoch_hlc(self._closes, self._highs, self._lows, n)
        if raw_k is None:
            return
        self._ks.append(raw_k)
        ks = int(self.config.k_smooth)
        kd = int(self.config.d_length)
        if len(self._ks) < max(ks, kd) + 2:
            return
        vfast = sum(list(self._ks)[-ks:]) / ks
        pks = list(self._ks)[:-1]
        vfast_p = sum(pks[-ks:]) / ks if len(pks) >= ks else vfast
        vslow = sum(list(self._ks)[-kd:]) / kd
        c0, c1, c2 = c, list(self._closes)[-2], list(self._closes)[-3]
        lvl = float(self.config.rev_level)
        if c2 < c1 and c0 > c1 and vfast > vslow and vfast > lvl:
            self._rev_pos = 1
        elif c2 > c1 and c0 < c1 and vfast < vslow and vfast < lvl:
            self._rev_pos = -1
        if self._prev_d_high is not None:
            vpp = (self._prev_d_high + self._prev_d_low + self._prev_d_close) / 3.0
            vr1 = 2.0 * vpp - self._prev_d_low
            vs1 = 2.0 * vpp - self._prev_d_high
            if c > vr1:
                self._fpp_pos = 1
            elif c < vs1:
                self._fpp_pos = -1
        day_key = datetime.fromtimestamp(bar.ts_event // 1_000_000_000, tz=timezone.utc).date()
        if self._day_key != day_key:
            self._prev_d_high, self._prev_d_low, self._prev_d_close = self._d_h, self._d_l, self._d_c
            self._d_h, self._d_l, self._d_c = h, l, c
            self._day_key = day_key
        else:
            self._d_h = max(self._d_h, h)
            self._d_l = min(self._d_l, l)
            self._d_c = c
        pos = (
            1
            if self._rev_pos == 1 and self._fpp_pos == 1
            else (-1 if self._rev_pos == -1 and self._fpp_pos == -1 else 0)
        )
        rev = bool(self.config.trade_reverse)
        sig = -pos if rev and pos != 0 else pos
        if sig == 1 and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif sig == -1 and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        elif sig == 0 and not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self.close_all_positions(iid, reduce_only=True)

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
