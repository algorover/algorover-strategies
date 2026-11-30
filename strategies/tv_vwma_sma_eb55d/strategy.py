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

STRATEGY_SLUG = "tv-vwma-sma-eb55d"


class _Series:
    def __init__(self, n: int, weighted: bool) -> None:
        self._n = n
        self._w = weighted
        self._c: deque[float] = deque(maxlen=n)
        self._v: deque[float] = deque(maxlen=n)

    def update(self, price: float, vol: float) -> float | None:
        self._c.append(price)
        self._v.append(vol)
        if len(self._c) < self._n:
            return None
        if not self._w:
            return sum(self._c) / len(self._c)
        num = sum(p * v for p, v in zip(self._c, self._v, strict=True))
        den = sum(self._v)
        return num / den if den else sum(self._c) / len(self._c)


class _Atr:
    def __init__(self, n: int) -> None:
        self._n = n
        self._tr: deque[float] = deque(maxlen=n)
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l if self._pc is None else max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        self._tr.append(tr)
        if len(self._tr) < self._n:
            return None
        self.v = sum(self._tr) / len(self._tr)
        return self.v


class VwmaSmaEb55dConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 13
    slow_len: PositiveInt = 26
    atr_len: PositiveInt = 21
    tp_mult: PositiveFloat = 1.0
    sl_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class VwmaSmaEb55d(Strategy):
    def __init__(self, config: VwmaSmaEb55dConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._fv = _Series(int(config.fast_len), True)
        self._fs = _Series(int(config.fast_len), False)
        self._atr = _Atr(int(config.atr_len))
        self._pfv = self._pfs = None
        self._long_tp = self._long_sl = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = float(bar.volume)
        fvw, fsm = self._fv.update(c, vol), self._fs.update(c, vol)
        atr = self._atr.update(h, l, c)
        if fvw is None or fsm is None or atr is None or self._pfv is None or self._pfs is None:
            self._pfv, self._pfs = fvw, fsm
            return
        up = crossed_over(self._pfv, self._pfs, fvw, fsm)
        dn = crossed_under(self._pfv, self._pfs, fvw, fsm)
        self._pfv, self._pfs = fvw, fsm
        iid = self.config.instrument_id
        if up:
            self._long_tp = c + atr * float(self.config.tp_mult)
            self._long_sl = c - atr * float(self.config.sl_mult)
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif dn:
            self._long_tp = c - atr * float(self.config.tp_mult)
            self._long_sl = c + atr * float(self.config.sl_mult)
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and self._long_tp and self._long_sl:
            if h >= self._long_tp or l <= self._long_sl:
                self.close_all_positions(iid, reduce_only=True)
                self._long_tp = self._long_sl = None
        elif self.portfolio.is_net_short(iid) and self._long_tp and self._long_sl:
            if l <= self._long_tp or h >= self._long_sl:
                self.close_all_positions(iid, reduce_only=True)
                self._long_tp = self._long_sl = None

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
                min_quantity=(float(self.instrument.min_quantity) if self.instrument.min_quantity else None),
                min_notional=(float(self.instrument.min_notional) if self.instrument.min_notional else None),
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
