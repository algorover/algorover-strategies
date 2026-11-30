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
from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(list(values)[-length:]) / length


def highest_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return max(list(values)[-length:])


def lowest_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return min(list(values)[-length:])


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    w = list(values)[-length:]
    m = sum(w) / length
    return math.sqrt(sum((x - m) ** 2 for x in w) / length)


def ema_step(prev: float | None, x: float, n: int) -> float | None:
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.v: float | None = None
        self.prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        self.prev = self.v
        if lo == 0:
            self.v = 100.0
        else:
            rs = g / lo
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


def macd_step(closes: deque[float], fast: int, slow: int, sig: int) -> tuple[float | None, float | None, float | None]:
    if len(closes) < slow + sig:
        return None, None, None
    ema_f = ema_s = None
    hist: list[float] = []
    macd_line = signal_line = None
    for c in closes:
        ema_f = ema_step(ema_f, c, fast)
        ema_s = ema_step(ema_s, c, slow)
        if ema_f is None or ema_s is None:
            continue
        macd_line = ema_f - ema_s
        signal_line = ema_step(signal_line, macd_line, sig)
        if signal_line is not None:
            hist.append(macd_line - signal_line)
    if not hist:
        return None, None, None
    return macd_line, signal_line, hist[-1]


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def chicago_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/Chicago"))
    return dt.hour * 60 + dt.minute


def ny_session(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    hm = dt.hour * 60 + dt.minute
    return 9 * 60 + 30 <= hm < 16 * 60

def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    diff = 2.0 * w_half - w_full
    seq = values[:-1] + [diff]
    return wma_tail(seq, sqrt_l) if len(seq) >= sqrt_l else wma_tail([diff] * sqrt_l, sqrt_l)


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
        up, down = h - self._ph, self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(p_dm)
        minus = self._minus.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (trur, plus, minus) or trur == 0:
            return None
        p, m = 100.0 * plus / trur, 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
        return adx


def ny_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def ny_dow(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.isoweekday()

STRATEGY_SLUG = "tv-cnps-367ce"


class Cnps367ceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    chop_len: PositiveInt = 14
    chop_thresh: PositiveFloat = 50.0
    adx_len: PositiveInt = 7
    adx_min: PositiveFloat = 20.0
    trend_len: PositiveInt = 200
    use_trend_filter: bool = True
    trix_len: PositiveInt = 8
    min_trix_slope: float = 0.0
    atr_len: PositiveInt = 7
    sl_pct: PositiveFloat = 0.02
    tp_pct: PositiveFloat = 0.06
    allow_reversal: bool = True
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.4
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Cnps367ce(Strategy):
    def __init__(self, config: Cnps367ceConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._trend_ema = _Ema(int(config.trend_len))
        self._e1 = _Ema(int(config.trix_len))
        self._e2 = _Ema(int(config.trix_len))
        self._e3 = _Ema(int(config.trix_len))
        self._atr = _Atr(int(config.atr_len))
        self._adx = _Adx(int(config.adx_len), int(config.adx_len))
        self._trix_prev: float | None = None
        self._trix: float | None = None
        self._stop_price: float | None = None
        self._tp_price: float | None = None
        self._atr1s: list[float] = []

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
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        cl = int(self.config.chop_len)
        if len(self._highs) < cl:
            return
        hh = max(self._highs[-cl:])
        ll = min(self._lows[-cl:])
        rng = hh - ll
        atr1 = self._atr.update(h, l, c)
        if atr1 is not None:
            self._atr1s.append(atr1)
        if rng == 0 or len(self._atr1s) < cl:
            return
        chop = 100 * math.log10(sum(self._atr1s[-cl:]) / rng) / math.log10(cl)
        self._adx.update(h, l, c)
        trend = self._trend_ema.update(c)
        e1 = self._e1.update(c)
        e2 = self._e2.update(e1) if e1 is not None else None
        e3 = self._e3.update(e2) if e2 is not None else None
        if e3 is None or trend is None or atr1 is None:
            return
        prev_trix = self._trix
        trix = 0.0 if prev_trix is None else (e3 - prev_trix) / prev_trix * 100 if prev_trix else 0.0
        if prev_trix is not None and prev_trix != 0:
            trix = (e3 - prev_trix) / prev_trix * 100.0
        else:
            trix = 0.0
        trix_slope = 0.0 if self._trix_prev is None else trix - self._trix_prev
        self._trix_prev = trix
        self._trix = e3
        filters = chop < float(self.config.chop_thresh) and self._adx.adx > float(self.config.adx_min)
        up_ok = (not self.config.use_trend_filter) or c > trend
        dn_ok = (not self.config.use_trend_filter) or c < trend
        long_trig = crossed_over(0.0 if prev_trix is None else prev_trix, 0.0, trix, 0.0) and abs(trix_slope) >= float(self.config.min_trix_slope)
        short_trig = crossed_under(0.0 if prev_trix is None else prev_trix, 0.0, trix, 0.0) and abs(trix_slope) >= float(self.config.min_trix_slope)
        sl_d = c * float(self.config.sl_pct)
        tp_d = c * float(self.config.tp_pct)
        if long_trig and filters and up_ok and ((not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) or (self.portfolio.is_net_short(iid) and self.config.allow_reversal)):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._stop_price = c - sl_d
            self._tp_price = c + tp_d
        if short_trig and filters and dn_ok and ((not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) or (self.portfolio.is_net_long(iid) and self.config.allow_reversal)):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._stop_price = c + sl_d
            self._tp_price = c - tp_d
        if self.portfolio.is_net_long(iid) and self._stop_price and self._tp_price:
            if l <= self._stop_price or h >= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price and self._tp_price:
            if h >= self._stop_price or l <= self._tp_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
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
            emit_order_sizing_rejection(self, reason=str(exc))
