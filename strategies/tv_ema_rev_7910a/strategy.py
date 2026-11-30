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


class _VwapDay:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def update(self, day: str, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = 0.0
            self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


def fib_pivot_r1(h: float, l: float, c: float) -> float:
    pp = (h + l + c) / 3.0
    return pp + 0.382 * (h - l)


def fib_pivot_s2(h: float, l: float, c: float) -> float:
    pp = (h + l + c) / 3.0
    return pp - 0.618 * (h - l)
STRATEGY_SLUG = "tv-ema-rev-7910a"


class EmaRev7910aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    open_long_above_pct: PositiveFloat = 9.0
    open_short_above_pct: PositiveFloat = 9.0
    close_below_pct: PositiveFloat = 1.0
    stop_loss_frac: PositiveFloat = 0.04
    trail_start_frac: PositiveFloat = 0.01
    trail_behind_frac: PositiveFloat = 0.01
    warmup_days: PositiveInt = 260
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class EmaRev7910a(Strategy):
    def __init__(self, config: EmaRev7910aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ema = _Ema(int(config.ema_length))
        self._closes: deque[float] = deque(maxlen=6000)
        self._highs: deque[float] = deque(maxlen=6000)
        self._lows: deque[float] = deque(maxlen=6000)
        self._entry: float | None = None
        self._bars_in_trade = 0
        self._run_extreme: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _distance_pct(self, close: float, ema: float) -> float:
        return abs((close - ema) / close) * 100.0

    def _trail_stop_long(self, close: float) -> float:
        if self._entry is None:
            return close
        base = self._entry * (1.0 - float(self.config.stop_loss_frac))
        if self._run_extreme is None:
            return base
        start = self._entry * (1.0 + float(self.config.trail_start_frac))
        if self._run_extreme > start:
            return self._run_extreme - self._run_extreme * float(self.config.trail_behind_frac)
        return base

    def _trail_stop_short(self, close: float) -> float:
        if self._entry is None:
            return close
        base = self._entry * (1.0 + float(self.config.stop_loss_frac))
        if self._run_extreme is None:
            return base
        start = self._entry * (1.0 - float(self.config.trail_start_frac))
        if self._run_extreme < start:
            return self._run_extreme + self._run_extreme * float(self.config.trail_behind_frac)
        return base

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        ema = self._ema.update(c)
        if ema is None:
            return
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        dist = self._distance_pct(c, ema)
        flat = (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        if not flat:
            self._bars_in_trade += 1
            if self.portfolio.is_net_long(iid):
                self._run_extreme = h if self._run_extreme is None else max(self._run_extreme, h)
                stop = self._trail_stop_long(c)
                if dist <= float(self.config.close_below_pct) or c <= stop:
                    self.close_all_positions(iid)
                    self._entry = self._run_extreme = None
                    self._bars_in_trade = 0
            elif self.portfolio.is_net_short(iid):
                self._run_extreme = l if self._run_extreme is None else min(self._run_extreme, l)
                stop = self._trail_stop_short(c)
                if dist <= float(self.config.close_below_pct) or c >= stop:
                    self.close_all_positions(iid)
                    self._entry = self._run_extreme = None
                    self._bars_in_trade = 0
            return
        long_sig = (
            dist > float(self.config.open_long_above_pct)
            and c < ema
        )
        short_sig = (
            dist > float(self.config.open_short_above_pct)
            and c > ema
        )
        if long_sig:
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._run_extreme = h
            self._bars_in_trade = 0
        elif short_sig:
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._run_extreme = l
            self._bars_in_trade = 0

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
