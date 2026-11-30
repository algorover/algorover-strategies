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

STRATEGY_SLUG = "tv-sm-pivot-6d324"


def _pivot_high(highs: list[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    center = len(highs) - right - 1
    pivot = highs[center]
    window = highs[center - left : center + right + 1]
    return pivot if pivot == max(window) else None


def _pivot_low(lows: list[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    center = len(lows) - right - 1
    pivot = lows[center]
    window = lows[center - left : center + right + 1]
    return pivot if pivot == min(window) else None


class SmPivot6d324Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_len: PositiveInt = 20
    enable_long: bool = True
    enable_short: bool = True
    long_sl_pct: PositiveFloat = 1.0
    long_tp_pct: PositiveFloat = 1.5
    short_sl_pct: PositiveFloat = 1.0
    short_tp_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmPivot6d324(Strategy):
    def __init__(self, config: SmPivot6d324Config) -> None:
        super().__init__(config)
        self.instrument = None
        period = int(config.pivot_len)
        cap = period * 2 + 8
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._updated_high: float | None = None
        self._updated_low: float | None = None
        self._ph_active = False
        self._pl_active = False
        self._entry: float | None = None
        self._side: str | None = None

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
        self._highs.append(h)
        self._lows.append(l)
        period = int(self.config.pivot_len)
        ph = _pivot_high(list(self._highs), period, period)
        pl = _pivot_low(list(self._lows), period, period)
        if ph is not None:
            self._updated_high = ph
            self._ph_active = True
        if pl is not None:
            self._updated_low = pl
            self._pl_active = True
        scr_high, scr_low = h, l
        buy = self._updated_high is not None and scr_high > self._updated_high and self._ph_active
        sell = self._updated_low is not None and scr_low < self._updated_low and self._pl_active
        if buy:
            self._ph_active = False
        if sell:
            self._pl_active = False
        iid = self.config.instrument_id
        if buy and self.config.enable_long:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
                self._entry, self._side = c, "long"
        elif sell and self.config.enable_short:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
                self._entry, self._side = c, "short"
        if self._entry is not None:
            if self._side == "long" and self.portfolio.is_net_long(iid):
                tp = self._entry * (1.0 + float(self.config.long_tp_pct) / 100.0)
                sl = self._entry * (1.0 - float(self.config.long_sl_pct) / 100.0)
                if h >= tp or l <= sl:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._side = None
            elif self._side == "short" and self.portfolio.is_net_short(iid):
                tp = self._entry * (1.0 - float(self.config.short_tp_pct) / 100.0)
                sl = self._entry * (1.0 + float(self.config.short_sl_pct) / 100.0)
                if l <= tp or h >= sl:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = self._side = None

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
