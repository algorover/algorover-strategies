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


import math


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


def _sma_list(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


class _SmmaLog:
    """Pine xsmma on log(drop1st(close))."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._prev_src: float | None = None

    def update(self, close: float) -> float | None:
        src = close if self._prev_src is not None else None
        self._prev_src = close
        if src is None:
            return None
        log_src = math.log(src)
        if self.v is None:
            self.v = log_src
            return None
        self.v = (self.v * (self.length - 1) + log_src) / self.length
        return math.exp(self.v)


class _HeikinAshi:
    def __init__(self) -> None:
        self.ha_open: float | None = None
        self.ha_close: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        ha_close = (o + h + l + c) / 4.0
        if self.ha_open is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self.ha_open + self.ha_close) / 2.0
        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)
        self.ha_open = ha_open
        self.ha_close = ha_close
        return ha_open, ha_high, ha_low, ha_close


STRATEGY_SLUG = "tv-macd-stoch-rsfrf"


class MacdStochRsfrfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stoch_len: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_len: PositiveInt = 14
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MacdStochRsfrf(Strategy):
    def __init__(self, config: MacdStochRsfrfConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=400)
        self._highs: deque[float] = deque(maxlen=40)
        self._lows: deque[float] = deque(maxlen=40)
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._macd_sig_ema: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._k_buf: deque[float] = deque(maxlen=8)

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
        c = bar.close.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._fast_ema = ema_step(self._fast_ema, c, self.config.macd_fast)
        self._slow_ema = ema_step(self._slow_ema, c, self.config.macd_slow)
        if self._fast_ema is None or self._slow_ema is None:
            return
        macd = self._fast_ema - self._slow_ema
        self._macd_sig_ema = ema_step(self._macd_sig_ema, macd, self.config.macd_signal)
        if self._macd_sig_ema is None:
            return
        signal = self._macd_sig_ema
        k_raw = stoch_k(self._highs, self._lows, self._closes, self.config.stoch_len)
        if k_raw is None:
            return
        self._k_buf.append(k_raw)
        if len(self._k_buf) < self.config.smooth_k:
            return
        k = sum(list(self._k_buf)[-self.config.smooth_k :]) / self.config.smooth_k
        d = sum(list(self._k_buf)[-self.config.smooth_d :]) / min(len(self._k_buf), self.config.smooth_d)
        rsi = rsi_from_closes(self._closes, self.config.rsi_len)
        if rsi is None:
            return
        long_cond = macd > signal and k > 50.0 and rsi > 50.0
        short_cond = macd < signal and k < 50.0 and rsi < 50.0
        exit_long = macd < signal
        exit_short = macd > signal
        iid = self.config.instrument_id
        if exit_long and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if exit_short and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        if long_cond:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif short_cond:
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
