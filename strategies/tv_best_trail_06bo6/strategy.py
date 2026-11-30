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

STRATEGY_SLUG = "tv-best-trail-06bo6"


class _SmaBuf:
    def __init__(self, n: int) -> None:
        self._d: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self._d.append(x)
        return None if len(self._d) < self._d.maxlen else sum(self._d) / len(self._d)


class BestTrail06bo6Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma: PositiveInt = 15
    slow_sma: PositiveInt = 45
    trail_pct: PositiveFloat = 0.03
    trail_trigger_pct: PositiveFloat = 0.02
    use_sl_trigger: bool = True
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BestTrail06bo6(Strategy):
    def __init__(self, config: BestTrail06bo6Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _SmaBuf(int(config.fast_sma))
        self._slow = _SmaBuf(int(config.slow_sma))
        self._pf = self._ps = None
        self._buy_trend = False
        self._entry = 0.0
        self._long_stop = 0.0
        self._short_stop = 999999.0
        self._long_trig_hit = False
        self._short_trig_hit = False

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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        f, s = self._fast.update(c), self._slow.update(c)
        if f is None or s is None:
            return
        if self._pf is None or self._ps is None:
            self._pf, self._ps = f, s
            return
        enter_long = crossed_over(self._pf, self._ps, f, s)
        enter_short = crossed_under(self._pf, self._ps, f, s)
        self._pf, self._ps = f, s
        if enter_long:
            self._buy_trend = True
            self._entry = c
            self._long_trig_hit = False
            self._long_stop = 0.0
        if enter_short:
            self._buy_trend = False
            self._entry = c
            self._short_trig_hit = False
            self._short_stop = 999999.0
        iid = self.config.instrument_id
        if self._buy_trend:
            stop_val = l * (1.0 - float(self.config.trail_pct))
            self._long_stop = max(stop_val, self._long_stop)
            trig = self._entry * (1.0 + float(self.config.trail_trigger_pct))
            if self.config.use_sl_trigger and h >= trig:
                self._long_trig_hit = True
            if self._long_trig_hit or not self.config.use_sl_trigger:
                if l < self._long_stop and self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid, reduce_only=True)
        else:
            stop_val = h * (1.0 + float(self.config.trail_pct))
            self._short_stop = min(stop_val, self._short_stop)
            trig = self._entry * (1.0 - float(self.config.trail_trigger_pct))
            if self.config.use_sl_trigger and l <= trig:
                self._short_trig_hit = True
            if self._short_trig_hit or not self.config.use_sl_trigger:
                if h > self._short_stop and self.portfolio.is_net_short(iid):
                    self.close_all_positions(iid, reduce_only=True)
        if enter_long:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif enter_short:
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
