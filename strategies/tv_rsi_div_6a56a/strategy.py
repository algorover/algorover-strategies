from __future__ import annotations

STRATEGY_SLUG = "tv-rsi-div-6a56a"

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

def lin_slope_pair(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    den = sum((x - x_mean) ** 2 for x in xs) or 1e-12
    a = num / den
    b = y_mean - a * x_mean
    return a, b


class RsiDiv6a56aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 14
    div_len: PositiveInt = 14
    tpb: PositiveFloat = 25.0
    sb: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RsiDiv6a56a(Strategy):
    def __init__(self, config: RsiDiv6a56aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=250)
        self._ttk: deque[int] = deque(maxlen=config.div_len)
        self._entry: float | None = None

    def _rsi(self, closes: list[float]) -> float | None:
        if len(closes) < self.config.rsi_len + 1:
            return None
        g, l = 0.0, 0.0
        for i in range(-self.config.rsi_len, 0):
            d = closes[i] - closes[i - 1]
            g += max(d, 0.0)
            l += max(-d, 0.0)
        if l == 0:
            return 100.0
        return 100 - 100 / (1 + g / l)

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
        n = self.config.div_len
        if len(self._closes) < n + 2:
            return
        closes = list(self._closes)
        rsis = []
        for i in range(n, len(closes) + 1):
            v = self._rsi(closes[:i])
            if v is not None:
                rsis.append(v)
        if len(rsis) < n:
            return
        xs = list(range(n))
        rsi_slice = rsis[-n:]
        price_slice = closes[-n:]
        a1, b1 = lin_slope_pair(xs, rsi_slice)
        a2, b2 = lin_slope_pair(xs, price_slice)
        r0, r1 = a1 * 0 + b1, a1 * 1 + b1
        p0, p1 = a2 * 0 + b2, a2 * 1 + b2
        cg = r0 < r1 and p0 > p1
        cr = r0 > r1 and p0 < p1
        ttk = 1 if cg else (-1 if cr else 0)
        self._ttk.append(ttk)
        hist = list(self._ttk)[:-1]
        long_cond = cg and (max(hist[-n // 2 :]) if len(hist) >= n // 2 else -1) < 1
        short_cond = cr and (min(hist[-n // 2 :]) if len(hist) >= n // 2 else 1) > -1
        if long_cond and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif short_cond and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._entry = c
        if self._entry is not None:
            if self.portfolio.is_net_long(self.config.instrument_id):
                if h >= self._entry * (1 + self.config.tpb / 100) or l <= self._entry * (1 - self.config.sb / 100):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry = None
            elif self.portfolio.is_net_short(self.config.instrument_id):
                if l <= self._entry * (1 - self.config.tpb / 100) or h >= self._entry * (1 + self.config.sb / 100):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry = None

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
