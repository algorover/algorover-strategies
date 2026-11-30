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

from collections import deque
from datetime import datetime, timedelta, timezone
from math import ceil, floor, log, pow
from zoneinfo import ZoneInfo


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return (sum((x - m) ** 2 for x in window) / length) ** 0.5


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self.prev: float | None = None

    def update(self, x: float) -> float | None:
        self.prev = self.v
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


class _SupertrendTv:
    def __init__(self, mult: float, period: int) -> None:
        self.mult = mult
        self._atr = _Atr(period)
        self.trend = 1
        self.dir = 1
        self.up = self.dn = 0.0
        self._up1 = self._dn1 = 0.0
        self._prev_c: float | None = None
        self._prev_dir: int = 1

    def update(self, h: float, l: float, c: float) -> tuple[int, int, int]:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        prev_dir = self.dir
        if atr is None or self._prev_c is None:
            self._prev_c = c
            return self.dir, prev_dir, self.dir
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
        self.dir = -1 if self.trend == 1 else 1
        return self.dir, prev_dir, self.dir


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


class _Wt:
    def __init__(self) -> None:
        self._esa = _Ema(10)
        self._d = _Ema(10)
        self._tci = _Ema(21)
        self.wt1 = 0.0
        self.wt2 = 0.0
        self._wt1_prev = 0.0
        self._wt2_prev = 0.0
        self._hist: deque[float] = deque(maxlen=8)

    def update(self, src: float) -> tuple[float, float, float, float]:
        esa = self._esa.update(src)
        if esa is None:
            return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev
        d = self._d.update(abs(src - esa))
        if d is None or d <= 0:
            return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev
        ci = (src - esa) / (0.015 * d)
        tci = self._tci.update(ci)
        if tci is None:
            return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev
        self._wt1_prev, self._wt2_prev = self.wt1, self.wt2
        self.wt1 = tci
        self._hist.append(tci)
        if len(self._hist) >= 4:
            self.wt2 = sum(list(self._hist)[-4:]) / 4.0
        return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev


def donchian_mid(highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n or len(lows) < n:
        return None
    return (max(highs[-n:]) + min(lows[-n:])) / 2.0


def percent_rank_tail(values: list[float], x: float) -> float:
    if len(values) < 5:
        return 50.0
    below = sum(1 for v in values if v < x)
    return 100.0 * below / len(values)
STRATEGY_SLUG = "tv-smc-mfx-f5b52"


class SmcMfxF5b52Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sens: PositiveFloat = 3.2
    rr_ratio: PositiveFloat = 2.5
    use_kz: bool = True
    swing_len: PositiveInt = 15
    loss_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_total_exposure_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0


class SmcMfxF5b52(Strategy):
    def __init__(self, config: SmcMfxF5b52Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._atr = _Atr(14)
        self._highs: deque[float] = deque(maxlen=60)
        self._lows: deque[float] = deque(maxlen=60)
        self._stop_price = self._tp_price = None
        self._entry = None
        self._utc3 = ZoneInfo("Etc/GMT-3")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _in_kz(self, ts: datetime) -> bool:
        if not bool(self.config.use_kz):
            return True
        t = ts.astimezone(self._utc3)
        m = t.hour * 60 + t.minute
        return (9 * 60 <= m < 12 * 60) or (13 * 60 <= m < 17 * 60)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        atr = self._atr.update(h, l, c)
        if atr is None or len(self._highs) < int(self.config.swing_len) + 2:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        sl = int(self.config.swing_len)
        if len(highs) < sl + 1:
            return
        ref_hi = max(highs[-sl - 1 : -1])
        ref_lo = min(lows[-sl - 1 : -1])
        prev_ref_hi = max(highs[-sl - 2 : -2]) if len(highs) > sl + 1 else ref_hi
        prev_ref_lo = min(lows[-sl - 2 : -2]) if len(lows) > sl + 1 else ref_lo
        has_idm = h > prev_ref_hi or l < prev_ref_lo
        prev_c = highs[-2] if len(highs) >= 2 else c
        long_c = prev_c <= ref_hi and c > ref_hi
        short_c = prev_c >= ref_lo and c < ref_lo
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        in_session = self._in_kz(ts)
        if self._entry is not None:
            if self.portfolio.is_net_long(iid):
                if c <= self._stop_price or (self._tp_price and c >= self._tp_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
            elif self.portfolio.is_net_short(iid):
                if c >= self._stop_price or (self._tp_price and c <= self._tp_price):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
        if in_session and has_idm and long_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            lp = float(self.config.loss_pct)
            self._stop_price = c * (1.0 - lp)
            self._tp_price = c * (1.0 + lp * float(self.config.rr_ratio))
            self._open(c, OrderSide.BUY)
        elif in_session and has_idm and short_c and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            lp = float(self.config.loss_pct)
            self._stop_price = c * (1.0 + lp)
            self._tp_price = c * (1.0 - lp * float(self.config.rr_ratio))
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
            emit_order_sizing_rejection(self, reason=str(exc))
