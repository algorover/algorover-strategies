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

STRATEGY_SLUG = "tv-pyramid-linreg-8f328"


class PyramidLinreg8f328Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema: PositiveInt = 250
    slow_ema: PositiveInt = 500
    hma_len: PositiveInt = 50
    linreg_len: PositiveInt = 25
    ema_filter: bool = True
    profit_pct: PositiveFloat = 3.0
    loss_pct: PositiveFloat = 10.0
    max_layers: PositiveInt = 7
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class PyramidLinreg8f328(Strategy):
    def __init__(self, config: PyramidLinreg8f328Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast = _Ema(int(config.fast_ema))
        self._slow = _Ema(int(config.slow_ema))
        self._closes: deque[float] = deque(maxlen=600)
        self._prev_lin: float | None = None
        self._prev_hma3: float | None = None
        self._hma3_raw: deque[float] = deque(maxlen=int(config.hma_len) + 4)
        self._layers = 0
        self._entry: float | None = None
        self._tp = self._stop_price = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        l = bar.low.as_double()
        h = bar.high.as_double()
        self._closes.append(c)
        v1 = self._fast.update(c)
        v2 = self._slow.update(c)
        lin = linreg_tail(list(self._closes), int(self.config.linreg_len), 0)
        p = max(1, int(self.config.hma_len) // 2)
        p3, p2 = max(1, p // 3), max(1, p // 2)
        prev_buf = deque(list(self._closes)[:-1], maxlen=len(self._closes))
        b = None
        if len(prev_buf) >= p:
            w1, w2, w3 = wma_tail(prev_buf, p3), wma_tail(prev_buf, p2), wma_tail(prev_buf, p)
            if w1 is not None and w2 is not None and w3 is not None:
                self._hma3_raw.append(3 * w1 - w2 - w3)
                b = wma_tail(self._hma3_raw, p)
        if None in (v1, v2, lin, b):
            self._prev_lin, self._prev_hma3 = lin, b
            return
        buy = (
            self._prev_lin is not None
            and self._prev_hma3 is not None
            and crossed_over(self._prev_lin, self._prev_hma3, lin, b)
        )
        filt_ok = (v1 > v2) or not self.config.ema_filter
        longsignal = filt_ok and buy
        iid = self.config.instrument_id
        if longsignal and self._layers < int(self.config.max_layers):
            if not self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._layers += 1
            if self._entry is None:
                self._entry = c
            self._tp = self._entry * (1.0 + float(self.config.profit_pct) / 100.0)
            self._stop_price = self._entry * (1.0 - float(self.config.loss_pct) / 100.0)
        if self.portfolio.is_net_long(iid) and self._tp is not None and self._stop_price is not None:
            if h >= self._tp or l <= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._layers = 0
                self._entry = self._tp = self._stop_price = None
        self._prev_lin, self._prev_hma3 = lin, b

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
