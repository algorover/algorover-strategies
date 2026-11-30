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

def linreg_tail(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if length == 1:
        return window[-1]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denom = sum((i - x_mean) ** 2 for i in range(length))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(list(values)[-length:]) / length


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n or len(highs) < n or len(lows) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


class _EmaSeed:
    def __init__(self, n: int) -> None:
        self.n = n
        self._seed: list[float] = []
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is not None:
            alpha = 2.0 / (self.n + 1)
            self.v = alpha * x + (1.0 - alpha) * self.v
            return self.v
        self._seed.append(x)
        if len(self._seed) < self.n:
            return None
        self.v = sum(self._seed) / self.n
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


class _Smma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
            return x
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


class _EhlersSmoothedRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=4)
        self._prev_x: float | None = None
        self._ups: deque[float] = deque(maxlen=length)
        self._downs: deque[float] = deque(maxlen=length)
        self.value = 0.0

    def update(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < 4:
            return None
        cs = list(self._closes)
        x = (cs[-1] + 2 * cs[-2] + 2 * cs[-3] + cs[-4]) / 6.0
        up = down = 0.0
        if self._prev_x is not None:
            if x > self._prev_x:
                up = x - self._prev_x
            elif x < self._prev_x:
                down = self._prev_x - x
        self._prev_x = x
        self._ups.append(up)
        self._downs.append(down)
        if len(self._ups) < self.length:
            return None
        cu, cd = sum(self._ups), sum(self._downs)
        self.value = cu / (cu + cd) if cu + cd else 0.0
        return self.value


class _DonchianMid:
    def __init__(self, n: int) -> None:
        self._h: deque[float] = deque(maxlen=n)
        self._l: deque[float] = deque(maxlen=n)

    def update(self, h: float, l: float) -> float | None:
        self._h.append(h)
        self._l.append(l)
        if len(self._h) < self._h.maxlen:
            return None
        return (max(self._h) + min(self._l)) / 2.0
STRATEGY_SLUG = "tv-cog-ssl-xjrtf"


class CogSslXjrtfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ssl_len1: PositiveInt = 12
    ssl_len2: PositiveInt = 13
    cog_len: PositiveInt = 25
    cog_m: PositiveInt = 5
    cog_pct: PositiveFloat = 6.0
    roc_len: PositiveInt = 2
    roc_thr: PositiveFloat = 10.0
    fixed_sl_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class CogSslXjrtf(Strategy):
    def __init__(self, config: CogSslXjrtfConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._highs: deque[float] = deque(maxlen=64)
        self._lows: deque[float] = deque(maxlen=64)
        self._hlv = 0
        self._cog_pos = 0.0
        self._last_long_t = 0
        self._last_short_t = 0
        self._bar_i = 0
        self._in_long = False
        self._in_short = False
        self._atr = _AtrRma(14)
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _ssl(self, c: float, h: float, l: float) -> tuple[float, float]:
        self._highs.append(h)
        self._lows.append(l)
        n1, n2 = int(self.config.ssl_len1), int(self.config.ssl_len2)
        sh = sma_tail(self._highs, n1)
        sl = sma_tail(self._lows, n2)
        if sh is None or sl is None:
            return 0.0, 0.0
        if c > sh:
            self._hlv = 1
        elif c < sl:
            self._hlv = -1
        ssl_dn = sh if self._hlv < 0 else sl
        ssl_up = sl if self._hlv < 0 else sh
        return ssl_up, ssl_dn

    def _cog_signal(self, c: float) -> float:
        ln, m = int(self.config.cog_len), int(self.config.cog_m)
        cs = list(self._closes)
        x = linreg_tail(cs, ln, m)
        if x is None:
            return self._cog_pos
        pct = float(self.config.cog_pct) / 100.0
        upper, lower = x + c * pct, x - c * pct
        if c > upper:
            self._cog_pos = 1.0
        elif c < lower:
            self._cog_pos = -1.0
        return self._cog_pos

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c, o = bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.open.as_double()
        self._closes.append(c)
        self._bar_i += 1
        ssl_up, ssl_dn = self._ssl(c, h, l)
        pos = self._cog_signal(c)
        possig = 1.0 if pos > 0 else (-1.0 if pos < 0 else 0.0)
        rl = int(self.config.roc_len)
        moving = False
        if len(self._closes) > rl:
            cs = list(self._closes)
            roc = 100.0 * (c - cs[-1 - rl]) / cs[-1 - rl] if cs[-1 - rl] else 0.0
            half = max(1, rl // 2)
            ema_roc = sum((cs[-i] - cs[-i - rl]) / cs[-i - rl] * 100.0 for i in range(1, half + 1)) / half
            thr = float(self.config.roc_thr) / 2.0
            moving = ema_roc > thr or ema_roc < -thr
        long = possig == 1.0 or (ssl_up > ssl_dn and moving)
        short = possig == -1.0 or (ssl_up < ssl_dn and moving)
        prev_long, prev_short = self._in_long, self._in_short
        if long:
            self._last_long_t = self._bar_i
        if short:
            self._last_short_t = self._bar_i
        long_flip = long and not prev_long and self._last_long_t > self._last_short_t
        short_flip = short and not prev_short and self._last_short_t > self._last_long_t
        self._in_long, self._in_short = long, short
        sl_pct = 0.01 * float(self.config.fixed_sl_pct)
        if long_flip:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        elif short_flip:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
        ent = self._entry
        if ent is not None and self.portfolio.is_net_long(iid):
            if l <= ent * (1.0 - sl_pct):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        elif ent is not None and self.portfolio.is_net_short(iid):
            if h >= ent * (1.0 + sl_pct):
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
            self._entry = price
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(self, reason=str(exc))
