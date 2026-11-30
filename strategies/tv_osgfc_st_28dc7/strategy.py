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

STRATEGY_SLUG = "tv-osgfc-st-28dc7"


def _fib_gauss_smth(closes: list[float], depth: int, extra: int) -> tuple[float, float]:
    """Close-source OSGFC: gaussian weighted MA plus 2-pole smoother; returns out, prev out."""
    if len(closes) < depth + 2:
        return closes[-1], closes[-2] if len(closes) > 1 else closes[-1]
    ws = [1.0] * depth
    window = closes[-depth:]
    out1 = sum(w * x for w, x in zip(ws, window)) / sum(ws)
    prev = closes[-2]
    a1 = 2.718281828 ** (-1.414 * 3.14159265 / extra)
    b1 = 2 * a1 * (2.718281828 ** (-1.414 * 3.14159265 / extra))
    coef1 = 1 - b1 + a1 * a1
    out = coef1 * out1 + b1 * prev + (-a1 * a1) * closes[-3]
    return out, prev


class _TvSuperTrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self._atr = _Atr(period)
        self.dir = 1

    def update(self, h: float, l: float, c: float) -> int:
        a = self._atr.update(h, l, c)
        if a is None:
            return self.dir
        mid = (h + l) / 2.0
        upper = mid + self.factor * a
        lower = mid - self.factor * a
        if self.dir == 1 and c < lower:
            self.dir = -1
        elif self.dir == -1 and c > upper:
            self.dir = 1
        return self.dir


class OsgfcSt28dc7Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smthper: PositiveInt = 10
    extrasmthper: PositiveInt = 10
    st_period: PositiveInt = 10
    st_factor: PositiveFloat = 3.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class OsgfcSt28dc7(Strategy):
    def __init__(self, config: OsgfcSt28dc7Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=500)
        self._st = _TvSuperTrend(config.st_period, config.st_factor)
        self._pout = None
        self._go_long = self._go_short = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        if len(self._closes) < self.config.smthper + 3:
            return
        out, sig = _fib_gauss_smth(list(self._closes), self.config.smthper, self.config.extrasmthper)
        go_long = self._pout is not None and crossed_over(self._pout, sig, out, sig)
        go_short = self._pout is not None and crossed_under(self._pout, sig, out, sig)
        st_dir = self._st.update(h, l, c)
        iid = self.config.instrument_id
        if go_long and st_dir < 0:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif go_short and st_dir > 0:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if go_short and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if go_long and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        self._pout = out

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
