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
from zoneinfo import ZoneInfo


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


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


def hma_tail(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_tail([2.0 * w_half - w_full], sqrt_l)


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


def rsi_series(values: list[float], length: int) -> float | None:
    rsi = _RsiWilder(length)
    out = None
    for v in values:
        out = rsi.update(v)
    return out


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


def ny_local(ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))


def in_ny_range(dt: datetime, sh: int, sm: int, eh: int, em: int) -> bool:
    cur = dt.hour * 60 + dt.minute
    return sh * 60 + sm <= cur <= eh * 60 + em


class _FisherChart:
    def __init__(self, length: int, weight: float) -> None:
        self.length = length
        self.weight = weight
        self.n_value1 = 0.0
        self.n_fish = 0.0
        self.value: float | None = None
        self.prev_value: float | None = None
        self.prev_smoothed: float | None = None
        self.trend = 0
        self._ps: list[float] = []

    def update(self, hl2: float) -> tuple[float | None, float | None, int, int]:
        self._ps.append(hl2)
        n = self.length
        if len(self._ps) < n:
            return None, None, self.trend, 0
        hh = max(self._ps[-n:])
        ll = min(self._ps[-n:])
        if hh == ll:
            v0 = 0.0
        else:
            v0 = 2.0 * ((hl2 - ll) / (hh - ll) - 0.5)
        v1_p = self.n_value1
        v1 = self.weight * v0 + (1.0 - self.weight) * v1_p
        v2 = max(min(v1, 0.9999), -0.9999)
        self.n_value1 = v1
        fisher = math.log((1.0 + v2) / (1.0 - v2))
        s_fisher_p = self.n_fish
        s_fisher = 0.5 * (fisher + s_fisher_p)
        self.n_fish = s_fisher
        s_round = round(s_fisher / 0.0001) * 0.0001
        prev_round = (
            round(self.prev_smoothed / 0.0001) * 0.0001
            if self.prev_smoothed is not None
            else s_round
        )
        prev_trend = self.trend
        if fisher > s_fisher and s_round - prev_round >= 0:
            self.trend = 1
        elif fisher < s_fisher and s_round - prev_round <= 0:
            self.trend = -1
        trend_chg = self.trend - prev_trend
        self.prev_smoothed = s_fisher
        self.prev_value = self.value
        self.value = s_fisher
        return s_fisher, self.prev_value, self.trend, trend_chg
STRATEGY_SLUG = "tv-sma-rsi-olpsd"


class SmaRsiOlpsdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 11
    slow_len: PositiveInt = 82
    rsi_len: PositiveInt = 14
    open_long_rsi: PositiveInt = 75
    open_short_rsi: PositiveInt = 25
    win_high_rsi: PositiveInt = 80
    win_low_rsi: PositiveInt = 20
    again_high_rsi: PositiveInt = 60
    again_low_rsi: PositiveInt = 40
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmaRsiOlpsd(Strategy):
    def __init__(self, config: SmaRsiOlpsdConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._cs: list[float] = []
        self._rsi = _RsiWilder(int(config.rsi_len))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self.long_f = False
        self.short_f = False
        self.long_open_pending = False
        self.short_open_pending = False
        self.long_rsi_over_buy = False
        self.short_rsi_over_sell = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        self._cs.append(c)
        fast = sma_tail(self._cs, int(self.config.fast_len))
        slow = sma_tail(self._cs, int(self.config.slow_len))
        rsi = self._rsi.update(c)
        if fast is None or slow is None or rsi is None or self._prev_fast is None or self._prev_slow is None:
            self._prev_fast, self._prev_slow = fast, slow
            return
        if crossed_over(self._prev_fast, self._prev_slow, fast, slow):
            self.short_rsi_over_sell = False
            self.long_f, self.short_f = True, False
            if rsi < float(self.config.open_long_rsi):
                if self.portfolio.is_net_short(iid):
                    self.close_all_positions(iid, reduce_only=True)
                if not self.portfolio.is_net_long(iid):
                    self._open(c, OrderSide.BUY)
            elif rsi >= float(self.config.open_long_rsi):
                self.long_open_pending = True
        if crossed_under(self._prev_fast, self._prev_slow, fast, slow):
            self.long_rsi_over_buy = False
            self.long_f, self.short_f = False, True
            if rsi > float(self.config.open_short_rsi):
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid, reduce_only=True)
                if not self.portfolio.is_net_short(iid):
                    self._open(c, OrderSide.SELL)
            elif rsi <= float(self.config.open_short_rsi):
                self.short_open_pending = True
        self._prev_fast, self._prev_slow = fast, slow
        if self.long_f and self.long_open_pending and not self.portfolio.is_net_long(iid) and rsi < float(self.config.open_long_rsi):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
            self.long_open_pending = False
        if self.short_f and self.short_open_pending and not self.portfolio.is_net_short(iid) and rsi > float(self.config.open_short_rsi):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
            self.short_open_pending = False
        if self.portfolio.is_net_long(iid) and self.long_f and rsi > float(self.config.win_high_rsi):
            self.close_all_positions(iid, reduce_only=True)
            self.long_rsi_over_buy = True
        if self.portfolio.is_net_short(iid) and self.short_f and rsi < float(self.config.win_low_rsi):
            self.close_all_positions(iid, reduce_only=True)
            self.short_rsi_over_sell = True
        if self.long_f and self.long_rsi_over_buy and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and rsi < float(self.config.again_high_rsi):
            self.long_rsi_over_buy = False
            self._open(c, OrderSide.BUY)
        if self.short_f and self.short_rsi_over_sell and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and rsi > float(self.config.again_low_rsi):
            self.short_rsi_over_sell = False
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
