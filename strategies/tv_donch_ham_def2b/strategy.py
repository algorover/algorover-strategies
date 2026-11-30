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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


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


class _Psar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start, self.inc, self.maximum = start, inc, maximum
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
            elif h > self._ep:
                self._ep = h
                self._af = min(self._af + self.inc, self.maximum)
        else:
            sar = sar + self._af * (self._ep - sar)
            if h > sar:
                self._uptrend = True
                sar = self._ep
                self._ep = h
                self._af = self.start
            elif l < self._ep:
                self._ep = l
                self._af = min(self._af + self.inc, self.maximum)
        self.value = sar
        return sar


class _Rsi:
    def __init__(self, n: int) -> None:
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None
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
        self.prev = self.value
        if lo == 0:
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._f = _Ema(fast)
        self._s = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.prev_line: float | None = None

    def update(self, c: float) -> float | None:
        ef = self._f.update(c)
        es = self._s.update(c)
        if ef is None or es is None:
            return None
        line = ef - es
        self._sig.update(line)
        self.prev_line = self.line
        self.line = line
        return line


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


def utc_dow(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.isoweekday()

from zoneinfo import ZoneInfo


def sum_n(arr: deque[float], length: int) -> float:
    if len(arr) < length:
        return 0.0
    return sum(list(arr)[-length:])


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


class _Sma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.n:
            return None
        return sum(self.buf) / self.n
STRATEGY_SLUG = "tv-donch-ham-def2b"


class DonchHamDef2bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_len: PositiveInt = 50
    tp_pct: PositiveFloat = 7.5
    need_long: bool = True
    need_short: bool = True
    tp_trailing: bool = True
    sl_center: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class DonchHamDef2b(Strategy):
    def __init__(self, config: DonchHamDef2bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._prev_center: float | None = None
        self._stop_price: float | None = None
        self._tp_price: float | None = None
        self._tpl: float | None = None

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
        n = int(self.config.channel_len)
        if len(self._highs) < n:
            return
        hh = max(list(self._highs)[-n:])
        ll = min(list(self._lows)[-n:])
        center = (hh + ll) / 2.0
        tpl = hh * (100.0 + float(self.config.tp_pct)) / 100.0 if self.config.tp_trailing else None
        tps = ll * (100.0 - float(self.config.tp_pct)) / 100.0 if self.config.tp_trailing else None
        if self.portfolio.is_net_long(iid):
            sl = center if self.config.sl_center else ll
            tp = tpl if tpl is not None else hh
            if l <= sl or h >= tp:
                self.close_all_positions(iid, reduce_only=True)
        elif self.portfolio.is_net_short(iid):
            sl = center if self.config.sl_center else hh
            tp = tps if tps is not None else ll
            if h >= sl or l <= tp:
                self.close_all_positions(iid, reduce_only=True)
        else:
            if self.config.need_long and h >= hh:
                self._open(c, OrderSide.BUY)
                self._stop_price = center if self.config.sl_center else ll
                self._tp_price = tpl
            elif self.config.need_short and l <= ll:
                self._open(c, OrderSide.SELL)
                self._stop_price = center if self.config.sl_center else hh
                self._tp_price = tps
        self._prev_center = center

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
