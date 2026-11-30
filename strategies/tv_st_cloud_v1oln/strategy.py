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


def _wma(vals: list[float], length: int) -> float | None:
    if len(vals) < length:
        return None
    window = vals[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def _hma_from_series(vals: list[float], period: int) -> float | None:
    half = max(1, period // 2)
    sqrt_l = max(1, int(round(period**0.5)))
    if len(vals) < period:
        return None
    raw: list[float] = []
    for end in range(period, len(vals) + 1):
        prefix = vals[:end]
        wh = _wma(prefix, half)
        wf = _wma(prefix, period)
        if wh is None or wf is None:
            return None
        raw.append(2.0 * wh - wf)
    if len(raw) < sqrt_l:
        return None
    return _wma(raw, sqrt_l)

STRATEGY_SLUG = "tv-st-cloud-v1oln"


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tr: deque[float] = deque(maxlen=n)
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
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


class _SuperTrend:
    def __init__(self, period: int, mult: float) -> None:
        self.atr = _Atr(period)
        self.mult = mult
        self.up_trend = 0.0
        self.down_trend = 0.0
        self.trend = 1
        self.line = 0.0

    def update(self, h: float, l: float, c: float, prev_c: float) -> None:
        a = self.atr.update(h, l, c)
        if a is None:
            return
        up_lev = (h + l) / 2.0 - self.mult * a
        dn_lev = (h + l) / 2.0 + self.mult * a
        up_trend = max(up_lev, self.up_trend) if prev_c > self.up_trend else up_lev
        down_trend = min(dn_lev, self.down_trend) if prev_c < self.down_trend else dn_lev
        trend = 1 if c > self.down_trend else -1 if c < up_trend else self.trend
        line = up_trend if trend == 1 else down_trend
        self.up_trend, self.down_trend, self.trend, self.line = up_trend, down_trend, trend, line


class StCloudV1olnConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cross_exit_only: bool = False
    multi1: PositiveFloat = 2.4
    period1: PositiveInt = 4
    multi2: PositiveFloat = 4.8
    period2: PositiveInt = 4
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StCloudV1oln(Strategy):
    def __init__(self, config: StCloudV1olnConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._st1 = _SuperTrend(config.period1, float(config.multi1))
        self._st2 = _SuperTrend(config.period2, float(config.multi2))
        self._prev_c: float | None = None
        self._prev_line1: float | None = None
        self._prev_line2: float | None = None
        self._in_long = False
        self._in_short = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        pc = self._prev_c if self._prev_c is not None else c
        self._st1.update(h, l, c, pc)
        self._st2.update(h, l, c, pc)
        line1, line2 = self._st1.line, self._st2.line
        if self._prev_line1 is None:
            self._prev_c, self._prev_line1, self._prev_line2 = c, line1, line2
            return
        xo1 = crossed_over(self._prev_c, self._prev_line1, c, line1)
        xu1 = crossed_under(self._prev_c, self._prev_line1, c, line1)
        xo2 = crossed_over(self._prev_c, self._prev_line2, c, line2)
        xu2 = crossed_under(self._prev_c, self._prev_line2, c, line2)
        long_sig = (xo1 and c > line2) or (xo2 and c > line1)
        short_sig = (xu1 and c < line2) or (xu2 and c < line1)
        cloud = (xu1 and c > line2) or (xo1 and c < line2) or (xu2 and c > line1) or (xo2 and c < line1)
        prev_il, prev_is = self._in_long, self._in_short
        self._in_long = True if long_sig else False if short_sig else self._in_long
        self._in_short = True if short_sig else False if long_sig else self._in_short
        allow_long = long_sig and (not prev_il if self.config.cross_exit_only else True)
        allow_short = short_sig and (not prev_is if self.config.cross_exit_only else True)
        iid = self.config.instrument_id
        if not self.config.cross_exit_only and cloud and (self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)):
            self.close_all_positions(iid, reduce_only=True)
        if allow_long and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif allow_short and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        self._prev_c, self._prev_line1, self._prev_line2 = c, line1, line2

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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
