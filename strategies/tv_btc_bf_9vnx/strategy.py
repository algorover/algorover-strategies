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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    return sum(window) / length


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n or len(highs) < n or len(lows) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def linreg_tail(values: list[float], length: int, offset: int = 0) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    n = len(window)
    x_mean = (n - 1) / 2.0
    y_mean = sum(window) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1 - offset)


def chop_index(highs: list[float], lows: list[float], trs: list[float], length: int) -> float | None:
    if len(trs) < length:
        return None
    sum_tr = sum(trs[-length:])
    hi = max(highs[-length:])
    lo = min(lows[-length:])
    span = hi - lo
    if span <= 0:
        return 100.0
    return 100.0 * math.log(sum_tr / span) / math.log(length)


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


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None
        self.value: float | None = None
        self.prev_value: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain, self.avg_loss = gain, loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        self.prev_value = self.value
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _EmaSeed:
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


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _EmaSeed(fast)
        self._slow = _EmaSeed(slow)
        self._sig = _EmaSeed(sig)
        self.line: float | None = None
        self.signal: float | None = None
        self.prev_line: float | None = None
        self.prev_signal: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        f = self._fast.update(x)
        s = self._slow.update(x)
        if f is None or s is None:
            return None, None
        self.prev_line, self.prev_signal = self.line, self.signal
        self.line = f - s
        sig = self._sig.update(self.line)
        if sig is None:
            return self.line, None
        self.signal = sig
        return self.line, sig


class _TripleEma:
    def __init__(self, r: int, s: int, u: int) -> None:
        self._r = _EmaSeed(r)
        self._s = _EmaSeed(s)
        self._u = _EmaSeed(u)

    def update(self, x: float) -> float | None:
        v1 = self._r.update(x)
        if v1 is None:
            return None
        v2 = self._s.update(v1)
        if v2 is None:
            return None
        return self._u.update(v2)


def _roc_pct(closes: list[float], length: int) -> float | None:
    if len(closes) <= length:
        return None
    base = closes[-1 - length]
    if base == 0:
        return 0.0
    return 100.0 * (closes[-1] - base) / base


def kst_value_fast(closes: list[float]) -> tuple[float | None, float | None]:
    if len(closes) < 50:
        return None, None
    rocs = ((10, 10), (15, 10), (20, 10), (30, 50))
    parts: list[float] = []
    weights = (1, 2, 3, 4)
    for idx, (roc_len, sma_len) in enumerate(rocs):
        vals: list[float] = []
        start = max(roc_len, sma_len)
        for i in range(start, len(closes)):
            base = closes[i - roc_len]
            if base == 0:
                roc = 0.0
            else:
                roc = 100.0 * (closes[i] - base) / base
            vals.append(roc)
        if len(vals) < sma_len:
            return None, None
        parts.append(weights[idx] * (sum(vals[-sma_len:]) / sma_len))
    return sum(parts), None

STRATEGY_SLUG = "tv-btc-bf-9vnx"


class BtcBf9vnxConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 4
    rsi_th: PositiveFloat = 30.0
    srsi_len: PositiveInt = 8
    srsi_smooth: PositiveInt = 4
    srsi_sell: PositiveFloat = 57.0
    norm_len: PositiveInt = 14
    macd_fast: PositiveInt = 11
    macd_slow: PositiveInt = 18
    macd_sig: PositiveInt = 6
    macd_sig_th: float = -2.0
    dma_sig_th: float = -1.0
    long_stop_pct: PositiveFloat = 5.0
    short_stop_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BtcBf9vnx(Strategy):
    def __init__(self, config: BtcBf9vnxConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=120)
        self._ohlc4: deque[float] = deque(maxlen=120)
        self._rsi = _RsiWilder(int(config.rsi_len))
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_sig))
        self._rs_hist: deque[float] = deque(maxlen=50)
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        ohlc4 = (o + h + l + c) / 4.0
        self._closes.append(c)
        self._ohlc4.append(ohlc4)
        rs = self._rsi.update(c)
        line, sig = self._macd.update(c)
        if rs is None or line is None or sig is None:
            return
        delta = line - sig
        self._rs_hist.append(rs)
        if len(self._rs_hist) < int(self.config.srsi_len):
            return
        rs_series = list(self._rs_hist)
        kk = stoch_k(rs_series, rs_series, rs_series, int(self.config.srsi_len))
        if kk is None:
            return
        k = sma_tail([kk], int(self.config.srsi_smooth)) or kk
        norm = sma_tail(list(self._ohlc4), int(self.config.norm_len))
        if norm is None:
            return
        threshold = c - norm
        prev_rs = self._rsi.prev_value
        prev_delta = self._macd.prev_line
        prev_sig = self._macd.prev_signal
        prev_delta_val = None
        if prev_delta is not None and prev_sig is not None:
            prev_delta_val = prev_delta - prev_sig
        long_sig = False
        if prev_delta_val is not None:
            long_sig = crossed_over(prev_delta_val, float(self.config.macd_sig_th), delta, float(self.config.macd_sig_th))
        if prev_rs is not None:
            long_sig = long_sig or crossed_over(prev_rs, float(self.config.rsi_th), rs, float(self.config.rsi_th))
        long_sig = long_sig and k < float(self.config.srsi_sell)
        short_sig = crossed_under(prev_delta_val or 0.0, 0.0, delta, 0.0) if prev_delta_val is not None else False
        if k > float(self.config.srsi_sell):
            short_sig = short_sig or (threshold < float(self.config.dma_sig_th))
        if self.portfolio.is_net_long(iid) and self._entry:
            stop = self._entry * (1.0 - float(self.config.long_stop_pct) / 100.0)
            if l <= stop:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        if self.portfolio.is_net_short(iid) and self._entry:
            stop = self._entry * (1.0 + float(self.config.short_stop_pct) / 100.0)
            if h >= stop:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        if long_sig and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif short_sig and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._entry = c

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
