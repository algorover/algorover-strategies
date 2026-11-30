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


from math import pi, tan


def linreg_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    n = len(window)
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    den = sum((i - x_mean) ** 2 for i in range(n))
    if den == 0:
        return window[-1]
    slope = sum((i - x_mean) * (window[i] - y_mean) for i in range(n)) / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


def tma_tail(values: deque[float], length: int) -> float | None:
    half = max(1, (length + 1) // 2)
    if len(values) < length + half:
        return None
    inner = []
    buf = list(values)
    for i in range(len(buf) - length + 1):
        chunk = buf[i : i + half]
        if len(chunk) < half:
            continue
        inner.append(sum(chunk) / len(chunk))
    if len(inner) < half:
        return None
    return sum(inner[-half:]) / half


def rsi_tail(gains: deque[float], losses: deque[float], length: int) -> float | None:
    if len(gains) < length:
        return None
    ag = sum(list(gains)[-length:]) / length
    al = sum(list(losses)[-length:]) / length
    if al == 0:
        return 100.0
    rs = ag / al
    return 100.0 - (100.0 / (1.0 + rs))


class _Heikin:
    def __init__(self) -> None:
        self.o: float | None = None
        self.c: float | None = None

    def step(self, o: float, h: float, l: float, c: float) -> float:
        hc = (o + h + l + c) / 4.0
        if self.o is None:
            ho = (o + c) / 2.0
        else:
            ho = (self.o + self.c) / 2.0
        self.o, self.c = ho, hc
        return hc


class _ZlMacd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast = fast
        self.slow = slow
        self.sig = sig
        self._fast_ema1 = self._fast_ema2 = None
        self._slow_ema1 = self._slow_ema2 = None
        self._sig_ema1 = self._sig_ema2 = None
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, close: float) -> tuple[float | None, float | None]:
        self._fast_ema1 = ema_step(self._fast_ema1, close, self.fast)
        self._fast_ema2 = ema_step(self._fast_ema2, self._fast_ema1, self.fast)
        self._slow_ema1 = ema_step(self._slow_ema1, close, self.slow)
        self._slow_ema2 = ema_step(self._slow_ema2, self._slow_ema1, self.slow)
        if None in (self._fast_ema1, self._fast_ema2, self._slow_ema1, self._slow_ema2):
            return None, None
        dema_f = 2 * self._fast_ema1 - self._fast_ema2
        dema_s = 2 * self._slow_ema1 - self._slow_ema2
        macd_line = dema_f - dema_s
        self._sig_ema1 = ema_step(self._sig_ema1, macd_line, self.sig)
        self._sig_ema2 = ema_step(self._sig_ema2, self._sig_ema1, self.sig)
        if self._sig_ema1 is None or self._sig_ema2 is None:
            return None, None
        sig_line = 2 * self._sig_ema1 - self._sig_ema2
        hist = macd_line - sig_line
        self.line, self.signal = macd_line, sig_line
        return macd_line, sig_line


class _KamaAurora:
    def __init__(self, length: int, fast: int, slow: int) -> None:
        self.length = length
        self.fast = fast
        self.slow = slow
        self._src: deque[float] = deque(maxlen=length + 2)
        self.value: float | None = None
        self.history: deque[float] = deque(maxlen=16)

    def update(self, src: float) -> float | None:
        self._src.append(src)
        if len(self._src) <= self.length:
            return None
        change = abs(src - self._src[-1 - self.length])
        vol = sum(abs(self._src[i] - self._src[i - 1]) for i in range(-self.length, 0))
        er = (change / vol) if vol else 0.0
        fa = 2.0 / (self.fast + 1)
        sa = 2.0 / (self.slow + 1)
        sc = (er * (fa - sa) + sa) ** 2
        prev = self.value if self.value is not None else src
        self.value = prev + sc * (src - prev)
        self.history.append(self.value)
        return self.value

    def rising(self, n: int) -> bool:
        if len(self.history) < n + 1:
            return False
        vals = list(self.history)[-(n + 1) :]
        return all(vals[i] > vals[i - 1] for i in range(1, len(vals)))

    def falling(self, n: int) -> bool:
        if len(self.history) < n + 1:
            return False
        vals = list(self.history)[-(n + 1) :]
        return all(vals[i] < vals[i - 1] for i in range(1, len(vals)))


class _Supertrend:
    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self._tr: deque[float] = deque(maxlen=period + 2)
        self._prev_c: float | None = None
        self._atr: float | None = None
        self._up: float | None = None
        self._dn: float | None = None
        self.trend: int = 1
        self.value: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int]:
        if self._prev_c is None:
            self._prev_c = c
            return None, self.trend
        tr = max(h - l, abs(h - self._prev_c), abs(l - self._prev_c))
        self._tr.append(tr)
        self._prev_c = c
        if len(self._tr) < self.period:
            return None, self.trend
        self._atr = sum(self._tr) / len(self._tr)
        mid = (h + l) / 2.0
        up = mid - self.factor * self._atr
        dn = mid + self.factor * self._atr
        if self._up is not None and c > self._up:
            up = max(up, self._up)
        if self._dn is not None and c < self._dn:
            dn = min(dn, self._dn)
        self._up, self._dn = up, dn
        if self.trend == -1 and c > self._dn:
            self.trend = 1
        elif self.trend == 1 and c < self._up:
            self.trend = -1
        self.value = self._up if self.trend == 1 else self._dn
        return self.value, self.trend


class _IirFilter:
    def __init__(self, length: int) -> None:
        self.length = length
        self._hist: deque[float] = deque(maxlen=8)
        self._out: deque[float] = deque(maxlen=8)
        cf = 2 * tan(2 * pi * (1 / max(1, length)) / 2)
        a0 = 8 + 8 * cf + 4 * cf**2 + cf**3
        self.c = cf**3 / a0
        self.d0 = -(-(8 - 8 * cf - 4 * cf**2 + 3 * cf**3)) / a0
        self.d1 = -(-(24 - 8 * cf + 4 * cf**2 + 3 * cf**3)) / a0
        self.d2 = -(-(-8 + 8 * cf - 4 * cf**2 + cf**3)) / a0

    def update(self, src: float) -> float:
        self._hist.append(src)
        if len(self._hist) < 4:
            self._out.append(src)
            return src
        h = list(self._hist)
        o1 = self._out[-1] if self._out else src
        o2 = self._out[-2] if len(self._out) > 1 else src
        o3 = self._out[-3] if len(self._out) > 2 else src
        val = (
            self.c * (h[-1] + h[-4] if len(h) >= 4 else h[-1])
            + 3 * self.c * (h[-2] + h[-3] if len(h) >= 3 else h[-1])
            + self.d0 * o1
            + self.d1 * o2
            + self.d2 * o3
        )
        self._out.append(val)
        return val
STRATEGY_SLUG = "tv-opt-scalp-145ea"


class OptScalp145eaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    ema_trend: PositiveInt = 200
    rsi_len: PositiveInt = 14
    min_score: PositiveInt = 4
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 1.5
    tp_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class OptScalp145ea(Strategy):
    def __init__(self, config: OptScalp145eaConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ef = self._es = self._e200 = None
        self._rsi_g: deque[float] = deque(maxlen=256)
        self._rsi_l: deque[float] = deque(maxlen=256)
        self._prev_c: float | None = None
        self._vols: deque[float] = deque(maxlen=64)
        self._bars_since = 999
        self._entry: float | None = None
        self._macd_hist: deque[float] = deque(maxlen=8)
        self._stoch_k: deque[float] = deque(maxlen=32)
        self._hs: deque[float] = deque(maxlen=12)
        self._ls: deque[float] = deque(maxlen=12)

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
        o, h, l, c, v = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        self._ef = ema_step(self._ef, c, int(self.config.ema_fast))
        self._es = ema_step(self._es, c, int(self.config.ema_slow))
        self._e200 = ema_step(self._e200, c, int(self.config.ema_trend))
        if self._prev_c is not None:
            d = c - self._prev_c
            self._rsi_g.append(max(d, 0.0))
            self._rsi_l.append(max(-d, 0.0))
        self._prev_c = c
        self._vols.append(v)
        self._hs.append(h)
        self._ls.append(l)
        rsi = rsi_tail(self._rsi_g, self._rsi_l, int(self.config.rsi_len))
        if None in (self._ef, self._es, self._e200) or rsi is None:
            return
        ema_cross_up = self._ef > self._es
        call = int(ema_cross_up) * 2 + int(self._ef > self._es) + int(45 < rsi < 65)
        call += int(c > self._e200) + int(c > o)
        put = int(not ema_cross_up) * 2 + int(self._ef < self._es) + int(35 < rsi < 55)
        put += int(c < self._e200) + int(c < o)
        self._bars_since += 1
        iid = self.config.instrument_id
        atr = None
        if len(self._hs) >= int(self.config.atr_len):
            trs = []
            prev = c
            for i in range(-int(self.config.atr_len), 0):
                hi, lo, cl = self._hs[i], self._ls[i], c if i == -1 else prev
                trs.append(max(hi - lo, abs(hi - prev), abs(lo - prev)))
            atr = sum(trs) / len(trs)
        if self._entry and atr and self.portfolio.is_net_long(iid):
            stop = self._entry - atr * float(self.config.atr_mult)
            tp = self._entry + atr * float(self.config.tp_mult)
            if l <= stop or h >= tp:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        elif self._entry and atr and self.portfolio.is_net_short(iid):
            stop = self._entry + atr * float(self.config.atr_mult)
            tp = self._entry - atr * float(self.config.tp_mult)
            if h >= stop or l <= tp:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        final_call = call >= int(self.config.min_score) and self._bars_since >= 5 and call > put
        final_put = put >= int(self.config.min_score) and self._bars_since >= 5 and put > call
        if final_call and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._bars_since = 0
        elif final_put and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._bars_since = 0
        if self.portfolio.is_net_long(iid) and final_put:
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None
        if self.portfolio.is_net_short(iid) and final_call:
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None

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
