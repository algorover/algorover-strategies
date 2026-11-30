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

STRATEGY_SLUG = "tv-atr-stop-3vxqe"


class AtrStop3vxqeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma: PositiveInt = 15
    slow_sma: PositiveInt = 45
    atr_length: PositiveInt = 14
    atr_mult: PositiveFloat = 2.0
    use_sl: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class AtrStop3vxqe(Strategy):
    def __init__(self, config: AtrStop3vxqeConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=int(config.slow_sma))
        self._trs: deque[float] = deque(maxlen=int(config.atr_length))
        self._pc: float | None = None
        self._pf: float | None = None
        self._ps: float | None = None
        self._entry_px: float | None = None
        self._stop_atr: float | None = None
        self._trend: str | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _atr(self) -> float | None:
        if len(self._trs) < self._trs.maxlen:
            return None
        return sum(self._trs) / len(self._trs)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        self._trs.append(tr)
        self._closes.append(c)
        if len(self._closes) < self.config.slow_sma:
            return
        fast = sum(list(self._closes)[-self.config.fast_sma :]) / self.config.fast_sma
        slow = sum(self._closes) / len(self._closes)
        pf, ps = self._pf, self._ps
        tid = self.config.instrument_id
        if pf is not None and ps is not None:
            if crossed_over(pf, ps, fast, slow):
                if self.portfolio.is_net_short(tid):
                    self.close_all_positions(tid, reduce_only=True)
                if not self.portfolio.is_net_long(tid):
                    self._open(c, OrderSide.BUY)
                self._entry_px = c
                atr = self._atr()
                self._stop_atr = (atr * self.config.atr_mult) if atr else None
                self._trend = "long"
            elif crossed_under(pf, ps, fast, slow):
                if self.portfolio.is_net_long(tid):
                    self.close_all_positions(tid, reduce_only=True)
                if not self.portfolio.is_net_short(tid):
                    self._open(c, OrderSide.SELL)
                self._entry_px = c
                atr = self._atr()
                self._stop_atr = (atr * self.config.atr_mult) if atr else None
                self._trend = "short"
        if self.config.use_sl and self._entry_px and self._stop_atr:
            if self._trend == "long" and self.portfolio.is_net_long(tid):
                if l <= self._entry_px - self._stop_atr:
                    self.close_all_positions(tid, reduce_only=True)
                    self._trend = None
            elif self._trend == "short" and self.portfolio.is_net_short(tid):
                if h >= self._entry_px + self._stop_atr:
                    self.close_all_positions(tid, reduce_only=True)
                    self._trend = None
        self._pf, self._ps = fast, slow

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
