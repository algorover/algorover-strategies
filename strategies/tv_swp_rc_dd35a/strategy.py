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
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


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
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return math.sqrt(max(var, 0.0))


def pivot_high(highs: list[float], left: int, right: int) -> float | None:
    if len(highs) < left + right + 1:
        return None
    i = len(highs) - 1 - right
    window = highs[i - left : i + right + 1]
    v = highs[i]
    if v != max(window):
        return None
    return v


def pivot_low(lows: list[float], left: int, right: int) -> float | None:
    if len(lows) < left + right + 1:
        return None
    i = len(lows) - 1 - right
    window = lows[i - left : i + right + 1]
    v = lows[i]
    if v != min(window):
        return None
    return v


def alma_tail(values: list[float], length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = offset * (length - 1)
    s = length / max(sigma, 1e-12)
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0.0:
        return None
    return total / norm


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


class _Sma:
    def __init__(self, n: int) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.buf.maxlen:
            return None
        return sum(self.buf) / len(self.buf)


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
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.line: float | None = None
        self.signal: float | None = None
        self.hist: float | None = None

    def update(self, c: float) -> None:
        self._fast.update(c)
        self._slow.update(c)
        if self._fast.v is None or self._slow.v is None:
            return
        self.line = self._fast.v - self._slow.v
        self._sig.update(self.line)
        self.signal = self._sig.v
        if self.signal is not None:
            self.hist = self.line - self.signal


class _SupertrendTv:
    def __init__(self, mult: float, period: int) -> None:
        self.mult = mult
        self._atr = _Atr(period)
        self.trend = 1
        self.up = self.dn = 0.0
        self._up1 = self._dn1 = 0.0
        self._prev_c: float | None = None

    def update(self, h: float, l: float, c: float) -> int:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None or self._prev_c is None:
            self._prev_c = c
            return 1 if self.trend == 1 else -1
        up = hl2 - self.mult * atr
        up = max(up, self._up1) if self._prev_c > self._up1 else up
        self._up1 = up
        dn = hl2 + self.mult * atr
        dn = min(dn, self._dn1) if self._prev_c < self._dn1 else dn
        self._dn1 = dn
        if self.trend == -1 and c > self._dn1:
            self.trend = 1
        elif self.trend == 1 and c < self._up1:
            self.trend = -1
        self.up, self.dn = up, dn
        self._prev_c = c
        return 1 if self.trend == 1 else -1


class _Dmi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tr = self._pdm = self._mdm = 0.0
        self._seeded = False
        self.di_plus = self.di_minus = 0.0

    def update(self, h: float, l: float, c: float, pc: float) -> None:
        up = h - pc if h > pc else 0.0
        down = pc - l if l < pc else 0.0
        pdm = up if up > down and up > 0 else 0.0
        mdm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if not self._seeded:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            self._seeded = True
            return
        self._tr = self._tr - self._tr / self.length + tr
        self._pdm = self._pdm - self._pdm / self.length + pdm
        self._mdm = self._mdm - self._mdm / self.length + mdm
        if self._tr > 0:
            self.di_plus = 100 * self._pdm / self._tr
            self.di_minus = 100 * self._mdm / self._tr


def hkt_ymd(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Hong_Kong"))
    return dt.year * 10000 + dt.month * 100 + dt.day


def hkt_session_active(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Hong_Kong"))
    hm = dt.hour * 60 + dt.minute
    return (9 * 60 + 15 <= hm < 12 * 60) or (13 * 60 <= hm < 16 * 60)


def hkt_first_30m_window(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Hong_Kong"))
    hm = dt.hour * 60 + dt.minute
    if hm < 9 * 60 + 15:
        return "before"
    if hm < 9 * 60 + 45:
        return "build"
    return "after"
STRATEGY_SLUG = "tv-swp-rc-dd35a"


class SwpRcDd35aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 8
    right_bars: PositiveInt = 8
    atr_len: PositiveInt = 14
    min_sweep_atr: PositiveFloat = 0.05
    max_sweep_atr: PositiveFloat = 0.80
    reclaim_bars: PositiveInt = 3
    close_buffer_atr: PositiveFloat = 0.02
    min_close_location: PositiveFloat = 0.60
    min_body_atr: PositiveFloat = 0.05
    use_ema: bool = True
    ema_len: PositiveInt = 200
    tp_pct: PositiveFloat = 0.40
    scale_step_pct: PositiveFloat = 0.30
    close_on_opposite: bool = True
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 0.80
    max_equivalent_leverage: PositiveFloat = 10.0


class SwpRcDd35a(Strategy):
    def __init__(self, config: SwpRcDd35aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(int(config.atr_len))
        self._ema = _Ema(int(config.ema_len))
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._opens: list[float] = []
        self._closes: list[float] = []
        self._bar_i = 0
        self.swing_high = self.swing_low = None
        self.swing_high_bar = self.swing_low_bar = -999
        self.high_swept = self.low_swept = False
        self.high_sweep_bar = self.low_sweep_bar = None
        self.high_sweep_level = self.low_sweep_level = None
        self.scale_stage = 0
        self.base_entry: float | None = None
        self.trade_dir = 0
        self._avg_px: float | None = None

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
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._bar_i += 1
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        lb, rb = int(self.config.left_bars), int(self.config.right_bars)
        ph = pivot_high(self._highs, lb, rb)
        pl = pivot_low(self._lows, lb, rb)
        if ph is not None:
            self.swing_high = ph
            self.swing_high_bar = self._bar_i - rb
            self.high_swept = False
        if pl is not None:
            self.swing_low = pl
            self.swing_low_bar = self._bar_i - rb
            self.low_swept = False
        atr_v = self._atr.update(h, l, c)
        ema_v = self._ema.update(c)
        if atr_v is None:
            return
        safe_atr = max(atr_v, 1e-8)
        bull_bias = (not bool(self.config.use_ema)) or (ema_v is not None and c > ema_v)
        bear_bias = (not bool(self.config.use_ema)) or (ema_v is not None and c < ema_v)
        body_atr = abs(c - o) / safe_atr
        bar_range = max(h - l, 1e-8)
        bull_loc = (c - l) / bar_range
        bear_loc = (h - c) / bar_range
        if self.swing_high is not None and not self.high_swept and self._bar_i > self.swing_high_bar:
            depth = (h - self.swing_high) / safe_atr
            if h > self.swing_high and float(self.config.min_sweep_atr) <= depth <= float(self.config.max_sweep_atr):
                self.high_swept = True
                self.high_sweep_bar = self._bar_i
                self.high_sweep_level = self.swing_high
        if self.swing_low is not None and not self.low_swept and self._bar_i > self.swing_low_bar:
            depth = (self.swing_low - l) / safe_atr
            if l < self.swing_low and float(self.config.min_sweep_atr) <= depth <= float(self.config.max_sweep_atr):
                self.low_swept = True
                self.low_sweep_bar = self._bar_i
                self.low_sweep_level = self.swing_low
        sell_reclaim = False
        buy_reclaim = False
        if self.high_swept and self.high_sweep_bar is not None and self.high_sweep_level is not None:
            if (
                self._bar_i - self.high_sweep_bar <= int(self.config.reclaim_bars)
                and c < self.high_sweep_level - safe_atr * float(self.config.close_buffer_atr)
                and bear_loc >= float(self.config.min_close_location)
                and body_atr >= float(self.config.min_body_atr)
                and bear_bias
            ):
                sell_reclaim = True
                self.high_swept = False
        if self.low_swept and self.low_sweep_bar is not None and self.low_sweep_level is not None:
            if (
                self._bar_i - self.low_sweep_bar <= int(self.config.reclaim_bars)
                and c > self.low_sweep_level + safe_atr * float(self.config.close_buffer_atr)
                and bull_loc >= float(self.config.min_close_location)
                and body_atr >= float(self.config.min_body_atr)
                and bull_bias
            ):
                buy_reclaim = True
                self.low_swept = False
        if sell_reclaim and buy_reclaim:
            sell_reclaim = buy_reclaim = False
        flat = self.portfolio.is_flat(iid)
        if flat:
            self.scale_stage = 0
            self.base_entry = None
            self.trade_dir = 0
            self._avg_px = None
        elif self._avg_px is not None:
            tp_long = self._avg_px * (1.0 + float(self.config.tp_pct) / 100.0)
            tp_short = self._avg_px * (1.0 - float(self.config.tp_pct) / 100.0)
            if self.portfolio.is_net_long(iid) and h >= tp_long:
                self.close_all_positions(iid, reduce_only=True)
                self.scale_stage = 0
                self.base_entry = None
                self.trade_dir = 0
                self._avg_px = None
                return
            if self.portfolio.is_net_short(iid) and l <= tp_short:
                self.close_all_positions(iid, reduce_only=True)
                self.scale_stage = 0
                self.base_entry = None
                self.trade_dir = 0
                self._avg_px = None
                return
        if buy_reclaim and (flat or self.portfolio.is_net_short(iid)):
            if self.portfolio.is_net_short(iid) and bool(self.config.close_on_opposite):
                self.close_all_positions(iid, reduce_only=True)
            if flat or self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.BUY)
                self.base_entry = c
                self.scale_stage = 1
                self.trade_dir = 1
                self._avg_px = c
        if sell_reclaim and (flat or self.portfolio.is_net_long(iid)):
            if self.portfolio.is_net_long(iid) and bool(self.config.close_on_opposite):
                self.close_all_positions(iid, reduce_only=True)
            if flat or self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.SELL)
                self.base_entry = c
                self.scale_stage = 1
                self.trade_dir = -1
                self._avg_px = c
        if self.base_entry is not None and 0 < self.scale_stage < 5:
            if self.trade_dir == 1 and self.portfolio.is_net_long(iid):
                nxt = self.base_entry * (1.0 - float(self.config.scale_step_pct) * self.scale_stage / 100.0)
                if l <= nxt:
                    self.scale_stage += 1
                    self._open(c, OrderSide.BUY)
                    if self._avg_px is not None:
                        self._avg_px = (self._avg_px + c) / 2.0
            elif self.trade_dir == -1 and self.portfolio.is_net_short(iid):
                nxt = self.base_entry * (1.0 + float(self.config.scale_step_pct) * self.scale_stage / 100.0)
                if h >= nxt:
                    self.scale_stage += 1
                    self._open(c, OrderSide.SELL)
                    if self._avg_px is not None:
                        self._avg_px = (self._avg_px + c) / 2.0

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
