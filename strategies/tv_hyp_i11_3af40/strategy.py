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
from datetime import datetime, timezone


def stoch_hlc(
    closes: deque[float], highs: deque[float], lows: deque[float], length: int
) -> float | None:
    if len(closes) < length:
        return None
    hc = list(highs)[-length:]
    lc = list(lows)[-length:]
    cc = closes[-1]
    hh, ll = max(hc), min(lc)
    if hh == ll:
        return 50.0
    return 100.0 * (cc - ll) / (hh - ll)


def stoch_of_rsi(rsi_vals: deque[float], length: int) -> float | None:
    if len(rsi_vals) < length:
        return None
    window = list(rsi_vals)[-length:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 50.0
    return 100.0 * (window[-1] - lo) / (hi - lo)


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value


class _RsiLen:
    def __init__(self, length: int) -> None:
        self.n = length
        self._prev: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        d = c - self._prev
        self._prev = c
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self._avg_gain is None:
            self._avg_gain, self._avg_loss = gain, loss
            return None
        self._avg_gain = (self._avg_gain * (self.n - 1) + gain) / self.n
        self._avg_loss = (self._avg_loss * (self.n - 1) + loss) / self.n
        if self._avg_loss == 0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)


class _ThreeLineBreak:
    def __init__(self) -> None:
        self.xtrend = 1
        self.xu = 0.0
        self.xu1 = 0.0
        self.xu2 = 0.0
        self.xu3 = 0.0
        self._ready = False

    def update(self, close: float) -> int:
        if not self._ready:
            self.xu = self.xu1 = self.xu2 = self.xu3 = close
            self._ready = True
            return self.xtrend
        pt, pxu, pxu1, pxu2, pxu3 = (
            self.xtrend,
            self.xu,
            self.xu1,
            self.xu2,
            self.xu3,
        )
        if pt == 1:
            if close > pxu:
                xu3, xu2, xu1, xu = pxu2, pxu1, pxu, close
                xtrend = 1
            elif close < pxu3:
                xu3 = xu2 = xu1 = pxu1
                xu = close
                xtrend = -1
            else:
                xtrend = 1
                xu, xu1, xu2, xu3 = pxu, pxu1, pxu2, pxu3
        else:
            if close > pxu3:
                xu3 = xu2 = xu1 = pxu1
                xu = close
                xtrend = 1
            elif close < pxu:
                xu3, xu2, xu1, xu = pxu2, pxu1, pxu, close
                xtrend = -1
            else:
                xtrend = -1
                xu, xu1, xu2, xu3 = pxu, pxu1, pxu2, pxu3
        self.xtrend, self.xu, self.xu1, self.xu2, self.xu3 = xtrend, xu, xu1, xu2, xu3
        return xtrend
STRATEGY_SLUG = "tv-hyp-i11-3af40"

class HypI113af40Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trading_mode: str = "Oversold or Trend"
    use_trailing_stop: bool = True
    use_take_profit: bool = True
    score_lookback_distance: PositiveInt = 20
    risk_capital_pct: PositiveFloat = 3.0
    take_profit_factor: PositiveFloat = 1.2
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class HypI113af40(Strategy):
    def __init__(self, config: HypI113af40Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._emas = [_PineEma(p) for p in range(1, 22)]
        self._sma_wins = [deque(maxlen=p) for p in range(1, 22)]
        self._score_buf: deque[float] = deque(maxlen=64)
        self._score_ema = _PineEma(int(config.score_lookback_distance))
        self._prev_os: float | None = None
        self._prev_tr: float | None = None
        self._cur_os: float | None = None
        self._cur_tr: float | None = None
        self._active_stop = 0.0
        self._lock_day = None
        self._entry_px = 0.0

    def _ratios(self, score: float) -> tuple[float | None, float | None]:
        self._score_buf.append(score)
        lb = int(self.config.score_lookback_distance)
        if len(self._score_buf) < lb:
            return None, None
        sma_s = sum(list(self._score_buf)[-lb:]) / lb
        ema_s = self._score_ema.update(score)
        if ema_s == 0:
            return None, None
        return sma_s / ema_s, ema_s / sma_s

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        score = 0
        for idx, period in enumerate(range(1, 22)):
            self._sma_wins[idx].append(c)
            ema = self._emas[idx].update(c)
            if len(self._sma_wins[idx]) < period:
                continue
            sma = sum(self._sma_wins[idx]) / period
            if ema > sma:
                score += 1
        self._prev_os, self._prev_tr = self._cur_os, self._cur_tr
        self._cur_os, self._cur_tr = self._ratios(float(score))
        day = datetime.fromtimestamp(bar.ts_event // 1_000_000_000, tz=timezone.utc).date()
        if self._lock_day != day:
            self._lock_day = None
        sl_f = 1.0 - float(self.config.risk_capital_pct) / 100.0 / float(self.config.leverage)
        if self.portfolio.is_net_long(iid):
            avg = self._entry_px if self._entry_px > 0 else c
            hit_stop = self._active_stop > 0 and l <= self._active_stop
            tp = avg * (1.0 + (float(self.config.risk_capital_pct) / 100.0) * float(self.config.take_profit_factor))
            if hit_stop or (bool(self.config.use_take_profit) and c > tp):
                self.close_all_positions(iid, reduce_only=True)
                self._active_stop = 0.0
                self._lock_day = day
            else:
                cand = h * sl_f if bool(self.config.use_trailing_stop) else avg * sl_f
                self._active_stop = max(self._active_stop, cand) if bool(self.config.use_trailing_stop) else cand
            return
        is_buy = self.config.trading_mode == "Always Buy"
        if not is_buy and self._prev_os is not None and self._cur_os is not None:
            is_buy = crossed_over(self._prev_os, 1.0, self._cur_os, 1.0)
        if not is_buy and self._prev_tr is not None and self._cur_tr is not None:
            is_buy = crossed_over(self._prev_tr, 1.0, self._cur_tr, 1.0)
        if is_buy and self._lock_day is None:
            self._open(c, OrderSide.BUY)
            self._active_stop = h * sl_f if bool(self.config.use_trailing_stop) else c * sl_f
            self._lock_day = day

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
            self._entry_px = price
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(self, reason=str(exc))
