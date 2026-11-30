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

STRATEGY_SLUG = "tv-htf-macd-mfi-60066"


class _Ema263:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def step(self, x: float) -> float:
        self.v = ema_step(self.v, x, self.length) if self.v is not None else x
        return self.v


class HtfMacdMfi60066Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 19
    fast_length: PositiveInt = 7
    slow_length: PositiveInt = 23
    signal_length: PositiveInt = 10
    mfi_length: PositiveInt = 15
    mfi_lower: PositiveInt = 12
    long_take_profit_pct: PositiveFloat = 4.0
    long_stop_pct: PositiveFloat = 8.0
    atr_period: PositiveInt = 40
    atr_sl_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HtfMacdMfi60066(Strategy):
    def __init__(self, config: HtfMacdMfi60066Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._highs: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=512)
        self._vols: deque[float] = deque(maxlen=512)
        self._tp_src: deque[float] = deque(maxlen=512)
        self._fast = _Ema263(config.fast_length)
        self._slow = _Ema263(config.slow_length)
        self._signal = _Ema263(config.signal_length)
        self._ribbon_fast = _Ema263(config.ribbon_period)
        self._ribbon_slow: deque[float] = deque(maxlen=256)
        self._atr = _Rma(config.atr_period)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._prev_mf: float | None = None
        self._mf_pos: deque[float] = deque(maxlen=64)
        self._mf_neg: deque[float] = deque(maxlen=64)
        self._entry_high: float | None = None
        self._entry_price: float | None = None
        self._tp_armed: bool = False
        self._trail_tp: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _mfi(self) -> float | None:
        if len(self._tp_src) < self.config.mfi_length + 1:
            return None
        pos = neg = 0.0
        tp = list(self._tp_src)
        vol = list(self._vols)
        for i in range(-self.config.mfi_length, 0):
            ch = tp[i] - tp[i - 1]
            if ch > 0:
                pos += vol[i] * tp[i]
            elif ch < 0:
                neg += vol[i] * tp[i]
        if neg == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + pos / neg)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume) if bar.volume else 0.0
        tp = (h + l + c) / 3.0
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._vols.append(v)
        self._tp_src.append(tp)
        rf = self._ribbon_fast.step(c)
        self._ribbon_slow.append(c)
        if len(self._ribbon_slow) < self.config.ribbon_period:
            return
        rs = sum(list(self._ribbon_slow)[-self.config.ribbon_period :]) / self.config.ribbon_period
        ut = rs < rf
        fast = self._fast.step(c)
        slow = self._slow.step(c)
        macd = fast - slow
        sig = self._signal.step(macd)
        mf = self._mfi()
        if mf is None:
            return
        tr = h - l
        if len(self._closes) >= 2:
            pc = self._closes[-2]
            tr = max(tr, abs(h - pc), abs(l - pc))
        atr = self._atr.update(tr)
        pm, ps, pmf = self._prev_macd, self._prev_signal, self._prev_mf
        macd_cross = pm is not None and ps is not None and crossed_over(pm, ps, macd, sig)
        mf_cross = pmf is not None and crossed_over(pmf, float(self.config.mfi_lower), mf, float(self.config.mfi_lower))
        entry = macd_cross or (mf_cross and ut)
        self._prev_macd, self._prev_signal, self._prev_mf = macd, sig, mf
        if entry and (not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(self.config.instrument_id)):
            self._open(c, OrderSide.BUY)
            self._entry_price = c
            self._entry_high = h
            self._tp_armed = False
            self._trail_tp = None
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return
        avg = self._entry_price or c
        fixed_sl = avg * (1.0 - self.config.long_stop_pct / 100.0)
        float_sl = (self._entry_high or h) - self.config.atr_sl_mult * (atr or 0.0)
        sl = max(fixed_sl, float_sl) if atr is not None else fixed_sl
        if c < sl:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None
            return
        if c > avg * (1.0 + self.config.long_take_profit_pct / 100.0):
            self._tp_armed = True
        if self._tp_armed:
            cand = c * (1.0 + self.config.long_take_profit_pct / 100.0 * 0.005)
            self._trail_tp = cand if self._trail_tp is None else max(self._trail_tp, cand)
            if self._trail_tp is not None and c < self._trail_tp:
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
