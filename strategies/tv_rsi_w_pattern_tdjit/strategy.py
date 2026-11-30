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

STRATEGY_SLUG = "tv-rsi-w-pattern-tdjit"


class RsiWPatternTdjitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 5
    buy_rsi_entry: PositiveFloat = 65.0
    ema_short: PositiveInt = 20
    ema_long: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RsiWPatternTdjit(Strategy):
    def __init__(self, config: RsiWPatternTdjitConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=512)
        self._rsi_hist: deque[float] = deque(maxlen=8)
        self._ema_s: float | None = None
        self._ema_l: float | None = None
        self._prev_rsi: float | None = None
        self._entry_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _rsi(self) -> float | None:
        return rsi_from_closes(self._closes, self.config.rsi_period)

    def _w_pattern(self, rsi: float) -> bool:
        hist = list(self._rsi_hist)
        if len(hist) < 5 or len(self._lows) < 5:
            return False
        r0, r1, r2, r3, r4 = rsi, hist[-1], hist[-2], hist[-3], hist[-4]
        lows = list(self._lows)
        low_ok = lows[-2] <= lows[-5] or lows[-3] <= lows[-5]
        return (
            r0 > r1
            and r0 >= 30
            and r1 < r2
            and r2 > r3
            and r3 < r4
            and low_ok
        )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        lo = bar.low.as_double()
        self._closes.append(c)
        self._lows.append(lo)
        self._ema_s = ema_step(self._ema_s, c, self.config.ema_short)
        self._ema_l = ema_step(self._ema_l, c, self.config.ema_long)
        rsi = self._rsi()
        if rsi is None or self._ema_s is None or self._ema_l is None:
            return
        ema_up = self._ema_s > self._ema_l
        w_ok = self._w_pattern(rsi)
        long_cond = ema_up and w_ok and 30 <= rsi <= self.config.buy_rsi_entry
        prev_rsi = self._prev_rsi
        self._prev_rsi = rsi
        self._rsi_hist.append(rsi)
        flat = (not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(self.config.instrument_id))
        if long_cond and flat:
            self._open(c, OrderSide.BUY)
            self._entry_price = c
        elif (
            not flat
            and self.portfolio.is_net_long(self.config.instrument_id)
            and prev_rsi is not None
            and crossed_over(prev_rsi, 10.0, rsi, 10.0)
        ):
            self._open(c, OrderSide.BUY)
        avg = self._entry_price
        if self.portfolio.is_net_long(self.config.instrument_id) and avg is not None:
            if prev_rsi is not None and crossed_over(prev_rsi, 75.0, rsi, 75.0) and c > avg:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                return
            sl = avg * (1.0 - self.config.stop_loss_pct / 100.0)
            if c < sl:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None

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
