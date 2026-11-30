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

from datetime import datetime, timezone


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


class _EmaSeed:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast = _EmaSeed(fast)
        self.slow = _EmaSeed(slow)
        self.sig = _EmaSeed(sig)
        self.line: float | None = None
        self.hist: float | None = None
        self.prev_hist: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None, float | None]:
        f = self.fast.update(x)
        s = self.slow.update(x)
        if f is None or s is None:
            return None, None, None
        self.line = f - s
        sig = self.sig.update(self.line)
        if sig is None:
            return self.line, None, None
        self.prev_hist = self.hist
        self.hist = self.line - sig
        return self.line, sig, self.hist


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def cci_tail(highs: list[float], lows: list[float], closes: list[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    hs, ls, cs = highs[-length:], lows[-length:], closes[-length:]
    tp = [(hs[i] + ls[i] + cs[i]) / 3.0 for i in range(length)]
    m = sum(tp) / length
    dev = sum(abs(x - m) for x in tp) / length
    if dev == 0:
        return 0.0
    return (tp[-1] - m) / (0.015 * dev)


def bangkok_session(ts_ns: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    hour = (dt.hour + 7) % 24
    return 13 <= hour < 23


class _RsiWilderSeed:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None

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
        if self.avg_loss == 0:
            return 100.0
        rs = self.avg_gain / self.avg_loss
        return 100.0 - 100.0 / (1.0 + rs)


def percent_rank_tail(values: list[float], x: float) -> float:
    if not values:
        return 0.0
    below = sum(1 for v in values if v < x)
    return 100.0 * below / len(values)
STRATEGY_SLUG = "tv-momo-imb-8e028"


class MomoImb8e028Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sl_pct: PositiveFloat = 0.008
    tp_pct: PositiveFloat = 0.018
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MomoImb8e028(Strategy):
    def __init__(self, config: MomoImb8e028Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=32)
        self._lows: deque[float] = deque(maxlen=32)
        self._opens: deque[float] = deque(maxlen=32)
        self._closes: deque[float] = deque(maxlen=32)
        self._last_high: float | None = None
        self._last_low: float | None = None
        self._trend = 0
        self._d_low: float | None = None
        self._d_high: float | None = None
        self._d_used = True
        self._s_low: float | None = None
        self._s_high: float | None = None
        self._s_used = True
        self._entry: float | None = None

    def _pivot_high(self) -> float | None:
        hs = list(self._highs)
        if len(hs) < 5:
            return None
        mid = hs[-3]
        if mid > hs[-5] and mid > hs[-4] and mid > hs[-2] and mid > hs[-1]:
            return mid
        return None

    def _pivot_low(self) -> float | None:
        ls = list(self._lows)
        if len(ls) < 5:
            return None
        mid = ls[-3]
        if mid < ls[-5] and mid < ls[-4] and mid < ls[-2] and mid < ls[-1]:
            return mid
        return None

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
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        ph, pl = self._pivot_high(), self._pivot_low()
        if ph is not None:
            self._last_high = ph
        if pl is not None:
            self._last_low = pl
        new_trend = self._trend
        if self._last_high is not None and c > self._last_high:
            new_trend = 1
        elif self._last_low is not None and c < self._last_low:
            new_trend = -1
        self._trend = new_trend
        rng = h - l
        bull_body = c - o
        bear_body = o - c
        bull_disp = bull_body > 0 and rng > 0 and bull_body > rng * 0.6
        bear_disp = bear_body > 0 and rng > 0 and bear_body > rng * 0.6
        if bull_disp:
            self._d_low, self._d_high, self._d_used = l, o, False
        if bear_disp:
            self._s_high, self._s_low, self._s_used = h, o, False
        first_demand = (
            not self._d_used
            and not bull_disp
            and self._d_low is not None
            and self._d_high is not None
            and l <= self._d_high
            and l >= self._d_low
        )
        first_supply = (
            not self._s_used
            and not bear_disp
            and self._s_high is not None
            and self._s_low is not None
            and h >= self._s_low
            and h <= self._s_high
        )
        if first_demand:
            self._d_used = True
        if first_supply:
            self._s_used = True
        sl = float(self.config.sl_pct)
        tp = float(self.config.tp_pct)
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            if l <= self._entry * (1.0 - sl) or h >= self._entry * (1.0 + tp):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        elif self.portfolio.is_net_short(iid) and self._entry is not None:
            if h >= self._entry * (1.0 + sl) or l <= self._entry * (1.0 - tp):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        long_entry = self._trend == 1 and first_demand
        short_entry = self._trend == -1 and first_supply
        if long_entry and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif short_entry and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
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
