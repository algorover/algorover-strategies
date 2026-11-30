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


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


class _Ema:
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
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _MacdLine:
    def __init__(self, fast: int = 12, slow: int = 26) -> None:
        self._ef = _Ema(fast)
        self._es = _Ema(slow)
        self.line: float | None = None
        self.prev: float | None = None

    def update(self, c: float) -> float | None:
        ef = self._ef.update(c)
        es = self._es.update(c)
        if ef is None or es is None:
            return None
        self.prev = self.line
        self.line = ef - es
        return self.line


def t3_value(values: list[float], length: int) -> float | None:
    if len(values) < length * 6:
        return None
    emas = [values]
    for _ in range(6):
        nxt: list[float] = []
        e = _Ema(length)
        for v in emas[-1]:
            out = e.update(v)
            if out is not None:
                nxt.append(out)
        if len(nxt) < length:
            return None
        emas.append(nxt)
    b = 0.7
    c1, c2, c3, c4 = -b**3, 3 * b**2 + 3 * b**3, -6 * b**2 - 3 * b - 3 * b**3, 1 + 3 * b + b**3 + 3 * b**2
    xe = emas
    if len(xe) < 7:
        return None
    return c1 * xe[6][-1] + c2 * xe[5][-1] + c3 * xe[4][-1] + c4 * xe[3][-1]


def hull_series_step(ps: list[float], keh: int) -> tuple[float | None, float | None]:
    half = max(1, round(keh / 2))
    sq = max(1, round(math.sqrt(keh)))
    if len(ps) < keh + 2:
        return None, None
    p0, p1 = ps[-1], ps[-2]
    n2ma = 2 * (wma_tail(ps, half) or 0) - (wma_tail(ps, keh) or 0)
    n2ma1 = 2 * (wma_tail(ps[:-1], half) or 0) - (wma_tail(ps[:-1], keh) or 0)
    n1 = wma_tail([n2ma], sq)
    n2 = wma_tail([n2ma1], sq)
    return n1, n2


def ma_choice(smoothing: str, values: list[float], length: int) -> float | None:
    if smoothing == "SMA":
        return sma_tail(values, length)
    if smoothing == "WMA":
        return wma_tail(values, length)
    if smoothing == "RMA":
        r = _Rma(length)
        out = None
        for v in values:
            out = r.update(v)
        return out
    e = _Ema(length)
    out = None
    for v in values:
        out = e.update(v)
    return out


def pivot(h: float, l: float, c: float) -> float:
    return (h + l + c) / 3.0
STRATEGY_SLUG = "tv-cei-emot-b1a94"


class CeiEmotB1a94Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 14
    long_thr: PositiveFloat = 0.1
    short_thr: PositiveFloat = 0.2
    vol_mult: PositiveFloat = 1.5
    cooldown: PositiveInt = 10
    max_hold: PositiveInt = 20
    loss_hold: PositiveInt = 10
    loss_thr: PositiveFloat = 0.02
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


def _body_ratio(o: float, c: float, h: float, l: float) -> float:
    rng = h - l
    return abs(c - o) / rng if rng else 0.0


class CeiEmotB1a94(Strategy):
    def __init__(self, config: CeiEmotB1a94Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._os: deque[tuple[float, float, float, float]] = deque(maxlen=256)
        self._vs: deque[float] = deque(maxlen=256)
        self._prev_avg: float | None = None
        self._cooldown = 0
        self._entry_long: float | None = None
        self._entry_short: float | None = None
        self._hold_long = 0
        self._hold_short = 0

    def _avg_osc(self) -> float | None:
        lb = int(self.config.lookback)
        if len(self._os) < lb + 3:
            return None
        bars = list(self._os)[-lb - 1 : -1]
        indec = fear = greed = 0.0
        for o, c, h, l in bars:
            br = _body_ratio(o, c, h, l)
            if br < 0.1:
                indec += 1.0
            uw = h - max(o, c)
            lw = min(o, c) - l
            body = abs(c - o) or 1e-9
            if uw / body > 0.5 and lw < body:
                fear += 1.0
            if lw / body > 0.5 and uw < body:
                greed += 1.0
        indec /= lb
        fear /= lb
        greed /= lb
        return (indec + fear + greed) / 3.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = bar.volume.as_double()
        self._os.append((o, c, h, l))
        self._vs.append(vol)
        avg = self._avg_osc()
        if avg is None or self._prev_avg is None:
            self._prev_avg = avg
            return
        long_sig = self._prev_avg <= float(self.config.long_thr) < avg
        short_sig = self._prev_avg <= float(self.config.short_thr) < avg
        self._prev_avg = avg
        if self._cooldown > 0:
            self._cooldown -= 1
        vol_avg = sma_tail(list(self._vs), int(self.config.lookback))
        if vol_avg is None:
            return
        flat = (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        if long_sig and flat and self._cooldown <= 0:
            self._open(c, OrderSide.BUY)
            self._entry_long, self._hold_long = c, 0
            self._cooldown = int(self.config.cooldown)
        if short_sig and flat and self._cooldown <= 0:
            self._open(c, OrderSide.SELL)
            self._entry_short, self._hold_short = c, 0
            self._cooldown = int(self.config.cooldown)
        if self.portfolio.is_net_long(iid):
            self._hold_long += 1
            ep = self._entry_long or c
            tp = c > o and vol > vol_avg * float(self.config.vol_mult) and c > ep
            time_win = self._hold_long >= int(self.config.max_hold) and c >= ep
            loss = self._hold_long >= int(self.config.loss_hold) and c < ep * (1.0 - float(self.config.loss_thr))
            if tp or time_win or loss:
                self.close_all_positions(iid, reduce_only=True)
                self._cooldown = int(self.config.cooldown)
                self._entry_long = None
        if self.portfolio.is_net_short(iid):
            self._hold_short += 1
            ep = self._entry_short or c
            tp = c < o and vol > vol_avg * float(self.config.vol_mult) and c < ep
            time_win = self._hold_short >= int(self.config.max_hold) and c <= ep
            loss = self._hold_short >= int(self.config.loss_hold) and c > ep * (1.0 + float(self.config.loss_thr))
            if tp or time_win or loss:
                self.close_all_positions(iid, reduce_only=True)
                self._cooldown = int(self.config.cooldown)
                self._entry_short = None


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
