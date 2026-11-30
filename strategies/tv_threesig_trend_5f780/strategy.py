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

STRATEGY_SLUG = "tv-threesig-trend-5f780"


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float:
        self.v = x if self.v is None else ema_step(self.v, x, self.n)
        return self.v


class ThreesigTrend5f780Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    avg_len: PositiveInt = 50
    roc_len: PositiveInt = 1
    avg_roc_len: PositiveInt = 10
    stoch_len: PositiveInt = 14
    smooth_k: PositiveInt = 3
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    macd_avg_length: PositiveInt = 9
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ThreesigTrend5f780(Strategy):
    def __init__(self, config: ThreesigTrend5f780Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=int(config.avg_len) + 5)
        self._highs: deque[float] = deque(maxlen=int(config.stoch_len) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.stoch_len) + 5)
        self._avg: deque[float] = deque(maxlen=int(config.avg_len) + int(config.avg_roc_len) + 5)
        self._rocs: deque[float] = deque(maxlen=int(config.avg_roc_len) + 2)
        self._fast = _Ema(int(config.fast_length))
        self._slow = _Ema(int(config.slow_length))
        self._macd_avg = _Ema(int(config.macd_avg_length))
        self._prev_macd_avg: float | None = None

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
        c = bar.close.as_double()
        h, l = bar.high.as_double(), bar.low.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        avg = sma_tail(self._closes, int(self.config.avg_len))
        if avg is None:
            return
        self._avg.append(avg)
        avs = list(self._avg)
        if len(avs) <= int(self.config.roc_len):
            return
        roc = avs[-1] - avs[-1 - int(self.config.roc_len)]
        self._rocs.append(roc)
        roc_s = sma_tail(self._rocs, int(self.config.avg_roc_len))
        if roc_s is None:
            return
        avg_roc_sig = 1 if roc_s > 0 else (-1 if roc_s < 0 else 0)
        if len(self._highs) < int(self.config.stoch_len):
            return
        hh = max(list(self._highs)[-int(self.config.stoch_len) :])
        ll = min(list(self._lows)[-int(self.config.stoch_len) :])
        raw_k = 100.0 * (c - ll) / (hh - ll) if hh > ll else 50.0
        k = sma_tail(deque([raw_k], maxlen=int(self.config.smooth_k)), int(self.config.smooth_k)) or raw_k
        stoch_sig = 1 if k <= self.config.oversold else (-1 if k >= self.config.overbought else 0)
        macd = self._fast.update(c) - self._slow.update(c)
        macd_avg = self._macd_avg.update(macd)
        if self._prev_macd_avg is None:
            self._prev_macd_avg = macd_avg
            return
        macd_sig = 1 if macd_avg > self._prev_macd_avg else (-1 if macd_avg < self._prev_macd_avg else 0)
        self._prev_macd_avg = macd_avg
        long_count = short_count = 0
        for sig in (macd_sig, stoch_sig, avg_roc_sig):
            if sig == 1:
                long_count += 1
            elif sig == -1:
                short_count += 1
        iid = self.config.instrument_id
        if long_count >= 2:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif short_count >= 2:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)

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
