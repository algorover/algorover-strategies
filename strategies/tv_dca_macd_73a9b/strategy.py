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

STRATEGY_SLUG = "tv-dca-macd-73a9b"


def _avg_down_levels(base: float, scale: float, count: int) -> list[float]:
    levels = [base]
    for _ in range(count - 1):
        levels.append(levels[-1] * scale + base)
    return levels


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        alpha = 2.0 / (self.n + 1.0)
        if self.v is None:
            self.v = x
            return None
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class DcaMacd73a9bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.5
    avg_down_pct: PositiveFloat = 0.5
    avg_down_scale: PositiveFloat = 1.2
    max_orders: PositiveInt = 12
    stoploss_on: bool = False
    stoploss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class DcaMacd73a9b(Strategy):
    def __init__(self, config: DcaMacd73a9bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _Ema(12)
        self._slow = _Ema(26)
        self._macd_line: float | None = None
        self._signal = _Ema(9)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._first_entry: float | None = None
        self._layers = 0
        self._avg_entry: float | None = None
        self._down_levels = _avg_down_levels(
            float(config.avg_down_pct) / 100.0,
            float(config.avg_down_scale),
            int(config.max_orders),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _macd_cross_up(self, c: float) -> bool:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return False
        macd = f - s
        prev_m = self._macd_line
        prev_s = self._prev_signal
        sig_v = self._signal.update(macd)
        self._macd_line = macd
        if prev_m is None or sig_v is None or prev_s is None:
            self._prev_signal = sig_v
            return False
        cross = prev_m <= prev_s and macd > sig_v
        self._prev_signal = sig_v
        return cross

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c, l = bar.close.as_double(), bar.low.as_double()
        buy = self._macd_cross_up(c)
        iid = self.config.instrument_id
        if buy and self._layers == 0 and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.BUY)
            self._first_entry = c
            self._avg_entry = c
            self._layers = 1
        elif self._layers > 0 and self.portfolio.is_net_long(iid) and self._first_entry is not None:
            idx = self._layers
            if idx < int(self.config.max_orders) and l <= self._first_entry * (1.0 - self._down_levels[idx]):
                self._open(c, OrderSide.BUY)
                self._layers += 1
                self._avg_entry = ((self._avg_entry or c) * (self._layers - 1) + c) / self._layers
            avg = self._avg_entry or c
            tp = avg * (1.0 + float(self.config.take_profit_pct) / 100.0)
            if c >= tp:
                self.close_all_positions(iid, reduce_only=True)
                self._layers = 0
                self._first_entry = self._avg_entry = None
            elif (
                self.config.stoploss_on
                and self._layers >= int(self.config.max_orders)
                and c <= avg * (1.0 - float(self.config.stoploss_pct) / 100.0)
            ):
                self.close_all_positions(iid, reduce_only=True)
                self._layers = 0
                self._first_entry = self._avg_entry = None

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
