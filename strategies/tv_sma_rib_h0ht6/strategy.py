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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


class _AtrRma:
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


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


def rsi_wilder_series(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    cs = list(closes)
    gain = loss = 0.0
    for i in range(-length, 0):
        ch = cs[i] - cs[i - 1]
        gain += max(ch, 0.0)
        loss += max(-ch, 0.0)
    avg_g, avg_l = gain / length, loss / length
    if avg_l == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_g / avg_l)


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._ef = _Ema(fast)
        self._es = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None
        self.prev_line: float | None = None
        self.prev_signal: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        self.prev_line, self.prev_signal = self.line, self.signal
        ef = self._ef.update(c)
        es = self._es.update(c)
        if ef is None or es is None:
            return None, None
        line = ef - es
        sig = self._sig.update(line)
        self.line = line
        self.signal = sig
        return line, sig


class _Psar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start = start
        self.inc = inc
        self.maximum = maximum
        self.value: float | None = None
        self._uptrend = True
        self._af = start
        self._ep = 0.0
        self._bars = 0

    def update(self, h: float, l: float) -> float | None:
        self._bars += 1
        if self._bars == 1:
            self._uptrend = True
            self._ep = h
            self.value = l
            self._af = self.start
            return self.value
        if self.value is None:
            return None
        sar = self.value
        if self._uptrend:
            sar = sar + self._af * (self._ep - sar)
            if l < sar:
                self._uptrend = False
                sar = self._ep
                self._ep = l
                self._af = self.start
            else:
                if h > self._ep:
                    self._ep = h
                    self._af = min(self._af + self.inc, self.maximum)
        else:
            sar = sar + self._af * (self._ep - sar)
            if h > sar:
                self._uptrend = True
                sar = self._ep
                self._ep = h
                self._af = self.start
            else:
                if l < self._ep:
                    self._ep = l
                    self._af = min(self._af + self.inc, self.maximum)
        self.value = sar
        return sar


class _JmaRsi:
    def __init__(self, length: int, phase: int, power: int) -> None:
        self.length = length
        self.phase = phase
        self.power = power
        self.e0 = 0.0
        self.e1 = 0.0
        self.e2 = 0.0
        self.jma = 0.0
        self.prev_jma: float | None = None
        self._init = False

    def update(self, src: float) -> float | None:
        phase_ratio = (
            0.5
            if self.phase < -100
            else 2.5
            if self.phase > 100
            else self.phase / 100.0 + 1.5
        )
        beta = 0.45 * (self.length - 1) / (0.45 * (self.length - 1) + 2)
        alpha = beta**self.power
        if not self._init:
            self.e0 = src
            self.jma = src
            self._init = True
            self.prev_jma = self.jma
            return None
        e0 = (1 - alpha) * src + alpha * self.e0
        e1 = (src - e0) * (1 - beta) + beta * self.e1
        e2 = (e0 + phase_ratio * e1 - self.jma) * (1 - alpha) ** 2 + (alpha**2) * self.e2
        prev = self.jma
        self.jma = e2 + self.jma
        self.e0, self.e1, self.e2 = e0, e1, e2
        self.prev_jma = prev
        return self.jma


def bars_since_last(flags: deque[bool]) -> int:
    for i, v in enumerate(reversed(flags)):
        if v:
            return i
    return len(flags)


def williams_r(h: float, l: float, c: float, highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return -50.0
    return -100.0 * (hh - c) / (hh - ll)


def mfi_like(
    src: float,
    prev_src: float | None,
    vol: float,
    buf: deque[tuple[float, float]],
    n: int,
) -> float | None:
    if prev_src is None:
        return None
    ch = src - prev_src
    upper = vol * src if ch > 0 else 0.0
    lower = vol * src if ch < 0 else 0.0
    buf.append((upper, lower))
    if len(buf) < n:
        return None
    window = list(buf)[-n:]
    su = sum(x[0] for x in window)
    sl = sum(x[1] for x in window)
    if su + sl == 0:
        return 50.0
    return 100.0 * su / (su + sl)


def stoch_rsi_smooth(rsi_hist: deque[float], stoch_len: int, smooth: int) -> float | None:
    if len(rsi_hist) < stoch_len:
        return None
    window = list(rsi_hist)[-stoch_len:]
    hi, lo = max(window), min(window)
    if hi == lo:
        k = 50.0
    else:
        k = 100.0 * (window[-1] - lo) / (hi - lo)
    return k if smooth <= 1 else k


def in_session_utc_minutes(ts_ns: int, sh: int, sm: int, eh: int, em: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    cur = dt.hour * 60 + dt.minute
    start = sh * 60 + sm
    end = eh * 60 + em
    if start <= end:
        return start <= cur <= end
    return cur >= start or cur <= end


def _hma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))

    def wma(win: list[float], n: int) -> float:
        den = n * (n + 1) / 2.0
        return sum(v * (i + 1) for i, v in enumerate(win[-n:])) / den

    w_half = wma(values, half)
    w_full = wma(values, length)
    return wma([2.0 * w_half - w_full], sqrt_l)


def _ma_series(kind: str, values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    if kind == "EMA":
        ema: float | None = None
        for v in values[-length:]:
            if ema is None:
                ema = v
            else:
                alpha = 2.0 / (length + 1.0)
                ema = alpha * v + (1.0 - alpha) * ema
        return ema
    if kind == "SMA":
        return sum(values[-length:]) / length
    if kind == "RMA":
        r: float | None = None
        for v in values[-length:]:
            r = v if r is None else (r * (length - 1) + v) / length
        return r
    if kind == "HMA":
        return _hma(values, length)
    return sum(values[-length:]) / length
STRATEGY_SLUG = "tv-sma-rib-h0ht6"


class SmaRibH0ht6Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_len: PositiveInt = 11
    smooth_loops: PositiveInt = 3
    filter_len: PositiveInt = 100
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmaRibH0ht6(Strategy):
    def __init__(self, config: SmaRibH0ht6Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._opens: list[float] = []
        self._closes: list[float] = []
        self._filter = _Ema(int(config.filter_len))
        self._prev_o: float | None = None
        self._prev_c: float | None = None

    def _smooth(self, series: list[float]) -> float | None:
        ema: float | None = None
        loops = int(self.config.smooth_loops)
        length = int(self.config.ribbon_len)
        src = series
        for _ in range(loops):
            out: list[float] = []
            e: float | None = None
            for x in src[-length * 2 :]:
                e = e if e is not None else x
                alpha = 2.0 / (length + 1.0)
                e = alpha * x + (1.0 - alpha) * e
                out.append(e)
            src = out
        return src[-1] if src else None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, c = bar.open.as_double(), bar.close.as_double()
        self._opens.append(o)
        self._closes.append(c)
        r_open = self._smooth(self._opens)
        r_close = self._smooth(self._closes)
        filt = self._filter.update(c)
        if r_open is None or r_close is None or filt is None:
            self._prev_o, self._prev_c = r_open, r_close
            return
        cross_up = self._prev_c is not None and self._prev_o is not None and self._prev_c <= self._prev_o and r_close > r_open
        cross_dn = self._prev_c is not None and self._prev_o is not None and self._prev_c >= self._prev_o and r_close < r_open
        cross_any = self._prev_c is not None and self._prev_o is not None and ((self._prev_c <= self._prev_o and r_close > r_open) or (self._prev_c >= self._prev_o and r_close < r_open))
        self._prev_o, self._prev_c = r_open, r_close
        if cross_up and c > filt:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif cross_dn and c < filt:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        elif cross_any and not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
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
            emit_order_sizing_rejection(self, reason=str(exc))
