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

STRATEGY_SLUG = "tv-him-ichimoku-ea7ye"


def _wma(vals: deque[float], length: int) -> float | None:
    if len(vals) < length:
        return None
    window = list(vals)[-length:]
    weights = range(1, length + 1)
    return sum(v * w for v, w in zip(window, weights)) / sum(weights)


def _hull(vals: deque[float], length: int) -> float | None:
    half = max(1, round(length / 2))
    root = max(1, round(sqrt(length)))
    n2 = _wma(vals, half)
    nma = _wma(vals, length)
    if n2 is None or nma is None:
        return None
    diff = n2 - nma
    buf = vals  # reuse close history for diff hull
    return _wma(deque(list(buf)[-root:], maxlen=root), root)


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


class HimIchimokuEa7yeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hull_len: PositiveInt = 12
    tenkan: PositiveInt = 9
    kijun: PositiveInt = 24
    span_b: PositiveInt = 51
    displacement: PositiveInt = 24
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 24
    macd_signal: PositiveInt = 9
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HimIchimokuEa7ye(Strategy):
    def __init__(self, config: HimIchimokuEa7yeConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=120)
        self._lag_closes: deque[float] = deque(maxlen=120)
        self._highs: deque[float] = deque(maxlen=60)
        self._lows: deque[float] = deque(maxlen=60)
        self._fast = _Ema(int(config.macd_fast))
        self._slow = _Ema(int(config.macd_slow))
        self._signal = _Ema(int(config.macd_signal))
        self._span_a: deque[float] = deque(maxlen=int(config.displacement) + 4)
        self._span_b: deque[float] = deque(maxlen=int(config.displacement) + 4)
        self._prev_n1: float | None = None
        self._prev_n2: float | None = None

    def _donchian(self, buf: deque[float], length: int) -> float | None:
        if len(buf) < length:
            return None
        window = list(buf)[-length:]
        return (max(window) + min(window)) / 2.0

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
        prev_c = self._closes[-1] if self._closes else c
        self._closes.append(c)
        self._lag_closes.append(prev_c)
        self._highs.append(h)
        self._lows.append(l)
        n1 = _hull(self._closes, int(self.config.hull_len))
        n2 = _hull(self._lag_closes, int(self.config.hull_len))
        tenkan = self._donchian(self._highs, int(self.config.tenkan))
        kijun = self._donchian(self._lows, int(self.config.kijun))
        sb = self._donchian(self._highs, int(self.config.span_b))
        if n1 is None or n2 is None or tenkan is None or kijun is None or sb is None:
            return
        span_a = (tenkan + kijun) / 2.0
        self._span_a.append(span_a)
        self._span_b.append(sb)
        disp = int(self.config.displacement)
        if len(self._span_a) <= disp or len(self._span_b) <= disp:
            return
        cloud_h = max(self._span_a[-disp - 1], self._span_b[-disp - 1])
        cloud_l = min(self._span_a[-disp - 1], self._span_b[-disp - 1])
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return
        macd = f - s
        sig = self._signal.update(macd)
        if sig is None:
            return
        iid = self.config.instrument_id
        long_c = (
            n1 > n2
            and c > n2
            and c > cloud_h
            and macd > sig
            and (tenkan > kijun or c > kijun)
        )
        short_c = (
            n1 < n2
            and c < n2
            and c < cloud_l
            and (macd < sig or tenkan < kijun or c < tenkan or c < kijun)
        )
        close_l = n1 < n2 and c < n2 and (macd < sig or tenkan < kijun or c < tenkan or c < kijun or c < cloud_l)
        close_s = n1 > n2 and c > n2 and (macd > sig or tenkan > kijun or c > tenkan or c > kijun or c > cloud_h)
        if long_c and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif short_c and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        if close_l and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if close_s and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        self._prev_n1, self._prev_n2 = n1, n2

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
