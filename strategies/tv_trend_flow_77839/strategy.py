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

STRATEGY_SLUG = "tv-trend-flow-77839"


class TrendFlow77839Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_len: PositiveInt = 2
    smooth_len: PositiveInt = 2
    sensitivity: PositiveFloat = 2.0
    use_sma_filter: bool = True
    sma_len: PositiveInt = 4
    use_macd_filter: bool = True
    macd_fast: PositiveInt = 2
    macd_slow: PositiveInt = 7
    macd_signal: PositiveInt = 2
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TrendFlow77839(Strategy):
    """Adaptive trend band flip; Pine short branch closes long only."""

    def __init__(self, config: TrendFlow77839Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=400)
        self._hlc3: deque[float] = deque(maxlen=400)
        self._trend = 0
        self._prev_trend = 0
        self._level = 0.0
        self._macd = self._signal = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _stdev(self, xs: list[float]) -> float:
        m = sum(xs) / len(xs)
        return sqrt(sum((x - m) ** 2 for x in xs) / len(xs))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        typ = (h + l + c) / 3.0
        self._closes.append(c)
        self._hlc3.append(typ)
        n = int(self.config.ema_len)
        if len(self._hlc3) < n * 2 + 2:
            return
        xs = list(self._hlc3)
        fast = ema_step(None, xs[-1], n)
        slow = ema_step(None, xs[-1], n * 2)
        for v in xs[-n * 2 :]:
            fast = ema_step(fast, v, n)
            slow = ema_step(slow, v, n * 2)
        basis = (fast + slow) / 2.0
        vol = self._stdev(xs[-n:])
        sv = ema_step(None, vol, int(self.config.smooth_len))
        for v in xs[-int(self.config.smooth_len) :]:
            sv = ema_step(sv, abs(v - basis), int(self.config.smooth_len))
        upper = basis + sv * self.config.sensitivity
        lower = basis - sv * self.config.sensitivity
        prev_trend = self._trend
        if self._trend == 0:
            self._trend = 1 if c > basis else -1
        if self._trend == 1:
            if c < lower:
                self._trend = -1
                self._level = upper
            else:
                self._level = lower
        else:
            if c > upper:
                self._trend = 1
                self._level = lower
            else:
                self._level = upper
        sma_ok = True
        if self.config.use_sma_filter:
            sma = sum(list(self._closes)[-int(self.config.sma_len) :]) / int(self.config.sma_len)
            sma_ok = c > sma
        macd_ok = True
        if self.config.use_macd_filter:
            self._macd = ema_step(self._macd, c, int(self.config.macd_fast))
            slow_m = ema_step(None, c, int(self.config.macd_slow))
            for v in list(self._closes)[-int(self.config.macd_slow) :]:
                slow_m = ema_step(slow_m, v, int(self.config.macd_slow))
            if self._macd is not None and slow_m is not None:
                line = self._macd - slow_m
                self._signal = ema_step(self._signal, line, int(self.config.macd_signal))
                macd_ok = self._signal is not None and line > self._signal
        long_sig = self._trend == 1 and prev_trend == -1 and sma_ok and macd_ok
        short_sig = self._trend == -1 and prev_trend == 1
        iid = self.config.instrument_id
        if long_sig and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.BUY)
        elif short_sig and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)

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
