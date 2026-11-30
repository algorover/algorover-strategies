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


def rsi_from_closes(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    window = list(closes)[-(length + 1) :]
    gains = losses = 0.0
    for i in range(1, len(window)):
        d = window[i] - window[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    h = max(list(highs)[-length:])
    lo = min(list(lows)[-length:])
    c = closes[-1]
    if h == lo:
        return 50.0
    return 100.0 * (c - lo) / (h - lo)


import math


def _linreg_vals(values: list[float], offset: int) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    sx = sy = sxx = sxy = 0.0
    for i, y in enumerate(values):
        sx += i
        sy += y
        sxx += i * i
        sxy += i * y
    den = n * sxx - sx * sx
    if den == 0:
        return values[-1]
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    return intercept + slope * ((n - 1) - offset)


def _stdev_vals(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))

STRATEGY_SLUG = "tv-tpsl-axe-179cf"


class TpslAxe179cfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    allow_long: bool = True
    allow_short: bool = True
    use_trend_filter: bool = False
    adx_threshold: PositiveFloat = 20.0
    use_tp_sl: bool = True
    tp_atr_mult: PositiveFloat = 2.0
    sl_atr_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    use_break_even: bool = True
    be_trigger_atr_mult: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TpslAxe179cf(Strategy):
    def __init__(self, config: TpslAxe179cfConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._fast: float | None = None
        self._slow: float | None = None
        self._atr = _Rma(config.atr_length)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._tp: float | None = None
        self._be_active: bool = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _atr_val(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if len(self._closes) >= 1:
            pc = self._closes[-1]
            tr = max(tr, abs(h - pc), abs(l - pc))
        return self._atr.update(tr)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._fast = ema_step(self._fast, c, self.config.fast_length)
        self._slow = ema_step(self._slow, c, self.config.slow_length)
        atr = self._atr_val(h, l, c)
        if self._fast is None or self._slow is None:
            return
        pf, ps = self._prev_fast, self._prev_slow
        bull = pf is not None and ps is not None and crossed_over(pf, ps, self._fast, self._slow)
        bear = pf is not None and ps is not None and crossed_under(pf, ps, self._fast, self._slow)
        self._prev_fast, self._prev_slow = self._fast, self._slow
        if bull and self.config.allow_long:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._open(c, OrderSide.BUY)
                self._entry = c
                self._be_active = False
                if self.config.use_tp_sl and atr is not None:
                    self._tp = c + self.config.tp_atr_mult * atr
                    self._stop_price = c - self.config.sl_atr_mult * atr
        elif bear and self.config.allow_short:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._open(c, OrderSide.SELL)
                self._entry = c
                self._be_active = False
                if self.config.use_tp_sl and atr is not None:
                    self._tp = c - self.config.tp_atr_mult * atr
                    self._stop_price = c + self.config.sl_atr_mult * atr
        if (not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(self.config.instrument_id)):
            self._entry = self._stop_price = self._tp = None
            return
        if self._entry is None or self._stop_price is None or self._tp is None or atr is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self.config.use_break_even and not self._be_active:
            trigger = self.config.be_trigger_atr_mult * atr
            if is_long and h >= self._entry + trigger:
                self._stop_price = self._entry
                self._be_active = True
            elif not is_long and l <= self._entry - trigger:
                self._stop_price = self._entry
                self._be_active = True
        if is_long and (l <= self._stop_price or h >= self._tp):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry = None
        elif not is_long and (h >= self._stop_price or l <= self._tp):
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
