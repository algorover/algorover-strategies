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
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


def linreg_tail(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    n = length
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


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


def wma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    weights = length * (length + 1) / 2.0
    return sum(w * (i + 1) for i, w in enumerate(window)) / weights


def hull_ma(closes: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sq = max(1, int(round(length**0.5)))
    if len(closes) < length:
        return None
    w1 = list(closes)[-half:]
    w2 = list(closes)[-length:]
    wma1 = sum(w * i for i, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
    wma2 = sum(w * i for i, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
    raw = 2 * wma1 - wma2
    buf: deque[float] = deque(maxlen=sq + 2)
    buf.append(raw)
    if len(buf) < sq:
        return None
    window = list(buf)[-sq:]
    return sum(w * i for i, w in enumerate(window, 1)) / (sq * (sq + 1) / 2)


def stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    h = max(list(highs)[-length:])
    lo = min(list(lows)[-length:])
    c = closes[-1]
    if h == lo:
        return 50.0
    return 100.0 * (c - lo) / (h - lo)


def stoch_d(fast: deque[float], length: int) -> float | None:
    if len(fast) < length:
        return None
    return sum(list(fast)[-length:]) / length


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._n = 0

    def update(self, x: float) -> float | None:
        self._n += 1
        if self.v is None:
            if self._n < self.length:
                return None
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _FldEngine:
    """Hurst FLD state machine (batch 383 uses package tv_hurst_fld_745dd)."""

    def __init__(self, *, signal_cycle: int, trade_cycle: int, trend_cycle: int, fld_smoothing: int) -> None:
        self._signal_lag = max(1, int(signal_cycle / 2.0 + 0.5))
        self._trade_lag = max(1, int(trade_cycle / 2.0 + 0.5))
        self._trend_lag = max(1, int(trend_cycle / 2.0 + 0.5))
        self._sma_window = max(1, fld_smoothing)
        self._sma_values: deque[float] = deque(maxlen=self._sma_window)
        max_lag = max(self._signal_lag, self._trade_lag, self._trend_lag)
        self._fld_history: deque[float] = deque(maxlen=max_lag + 2)
        self._state = 0

    def update(self, source: float) -> int | None:
        self._sma_values.append(source)
        if len(self._sma_values) < self._sma_window:
            return None
        fld_out = sum(self._sma_values) / len(self._sma_values)
        self._fld_history.append(fld_out)
        max_lag = max(self._signal_lag, self._trade_lag, self._trend_lag)
        if len(self._fld_history) <= max_lag:
            return None
        items = list(self._fld_history)
        signal = items[-1 - self._signal_lag]
        trade = items[-1 - self._trade_lag]
        trend = items[-1 - self._trend_lag]
        price = source
        if signal > trade and trade > trend:
            self._state = 1
        if self._state == 1 and price < signal:
            self._state = 2
        if signal < trade and trade > trend:
            self._state = 3
        if self._state == 3 and price < signal:
            self._state = 4
        if signal < trade and trade < trend:
            self._state = 5
        if self._state == 5 and price < signal:
            self._state = 6
        if signal > trade and trade < trend:
            self._state = 7
        if self._state == 7 and price < signal:
            self._state = 8
        return self._state


class _Adx:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._adx = _Rma(adxlen)
        self._ph = self._pl = self._pc = None
        self.adx = 0.0

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        down = self._pl - l
        plus_dm = up if up > down and up > 0 else 0.0
        minus_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(plus_dm)
        minus = self._minus.update(minus_dm)
        self._ph, self._pl, self._pc = h, l, c
        if trur is None or plus is None or minus is None or trur == 0:
            return None
        p = 100.0 * plus / trur
        m = 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        return self.adx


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


class _Smma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._seed: deque[float] = deque(maxlen=256)

    def update(self, src: float) -> float | None:
        if self.v is None:
            self._seed.append(src)
            if len(self._seed) < self.length:
                return None
            self.v = sum(self._seed) / self.length
            return self.v
        self.v = (self.v * (self.length - 1) + src) / self.length
        return self.v


def tema_value(closes: deque[float], length: int) -> float | None:
    if len(closes) < length * 3:
        return None
    e1 = _Ema(length)
    e2 = _Ema(length)
    e3 = _Ema(length)
    e1v = e2v = e3v = None
    for x in closes:
        e1v = e1.update(x)
    if e1v is None:
        return None
    for x in closes:
        e2v = e2.update(e1v)
    for x in closes:
        e3v = e3.update(e2v if e2v is not None else x)
    if e1v is None or e2v is None or e3v is None:
        return None
    return 3.0 * (e1v - e2v) + e3v


def tema_tail(closes: deque[float], length: int) -> float | None:
    if len(closes) < length * 3:
        return None
    e1 = e2 = e3 = None
    for c in closes:
        e1 = ema_step(e1, c, length)
    for c in closes:
        if e1 is None:
            return None
        e2 = ema_step(e2, e1, length)
    for c in closes:
        if e2 is None:
            return None
        e3 = ema_step(e3, e2, length)
    if e1 is None or e2 is None or e3 is None:
        return None
    return 3.0 * (e1 - e2) + e3

from datetime import datetime, timezone


def macd_lines(closes: deque[float], fast: int, slow: int, sig: int) -> tuple[float | None, float | None]:
    ema_f: float | None = None
    ema_s: float | None = None
    sig_v: float | None = None
    macd_hist: list[float] = []
    for c in closes:
        ema_f = ema_step(ema_f, c, fast)
        ema_s = ema_step(ema_s, c, slow)
        if ema_f is None or ema_s is None:
            continue
        m = ema_f - ema_s
        macd_hist.append(m)
        sig_v = ema_step(sig_v, m, sig)
    if not macd_hist or sig_v is None:
        return None, None
    return macd_hist[-1], sig_v


def typical_vwap_bars(bars: deque[tuple[float, float, float, float]]) -> float | None:
    if not bars:
        return None
    num = den = 0.0
    for h, l, c, v in bars:
        tp = (h + l + c) / 3.0
        vol = max(v, 1.0)
        num += tp * vol
        den += vol
    return num / den if den else None
STRATEGY_SLUG = "tv-stoch-ma-28f69"


class StochMa28f69Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    k_len: PositiveInt = 14
    d_len: PositiveInt = 2
    ob: PositiveInt = 80
    os: PositiveInt = 20
    ema_fast: PositiveInt = 4
    ema_slow: PositiveInt = 40
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 3.0
    rr: PositiveFloat = 1.1
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StochMa28f69(Strategy):
    def __init__(self, config: StochMa28f69Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=180)
        self._lows: deque[float] = deque(maxlen=180)
        self._closes: deque[float] = deque(maxlen=180)
        self._ks: deque[float] = deque(maxlen=32)
        self._ema1 = _Ema(int(config.ema_fast))
        self._ema2 = _Ema(int(config.ema_slow))
        self._atr = _Atr(int(config.atr_len))
        self._sl: float | None = None
        self._tp: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        k_raw = stoch_k(self._highs, self._lows, self._closes, int(self.config.k_len))
        ema1 = self._ema1.update(c)
        ema2 = self._ema2.update(c)
        atr = self._atr.update(h, l, c)
        if k_raw is None or ema1 is None or ema2 is None or atr is None:
            return
        self._ks.append(k_raw)
        d = sma_tail(self._ks, int(self.config.d_len))
        if d is None or len(self._ks) < 2:
            return
        pk, pd = self._ks[-2], d
        stoch_bull = crossed_over(pk, pd, k_raw, d)
        stoch_bear = crossed_over(pd, pk, d, k_raw)
        os_ok = k_raw < float(self.config.os)
        ob_ok = k_raw > float(self.config.ob)
        bull_zone = c < ema1 and c >= ema2 and ema1 > ema2
        bear_zone = c > ema1 and c <= ema2 and ema1 < ema2
        iid = self.config.instrument_id
        flat = not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)
        if self._sl and self._tp:
            if self.portfolio.is_net_long(iid) and (l <= self._sl or h >= self._tp):
                self.close_all_positions(iid, reduce_only=True)
                self._sl = self._tp = None
            elif self.portfolio.is_net_short(iid) and (h >= self._sl or l <= self._tp):
                self.close_all_positions(iid, reduce_only=True)
                self._sl = self._tp = None
        if flat and stoch_bull and os_ok and bull_zone:
            dist = atr * float(self.config.atr_mult)
            self._sl = c - dist
            self._tp = c + dist * float(self.config.rr)
            self._open(c, OrderSide.BUY)
        elif flat and stoch_bear and ob_ok and bear_zone:
            dist = atr * float(self.config.atr_mult)
            self._sl = c + dist
            self._tp = c - dist * float(self.config.rr)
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
