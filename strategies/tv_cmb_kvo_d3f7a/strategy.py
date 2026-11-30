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


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value


class _Rsi:
    def __init__(self, length: int) -> None:
        self.n = length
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
        gain = max(d, 0.0)
        loss = max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain = gain
            self.avg_loss = loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


def utc_hour_min(ts_ns: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour, dt.minute


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = sum((x - mx) ** 2 for x in xs)
    deny = sum((y - my) ** 2 for y in ys)
    if denx <= 0 or deny <= 0:
        return None
    return num / ((denx * deny) ** 0.5)


def pvsra_color(o: float, h: float, l: float, c: float, vol: float, prev_vols: list[float]) -> int:
    if len(prev_vols) < 2:
        return 0
    av = (prev_vols[-1] + prev_vols[-2]) / 2.0
    if av <= 0:
        return 0
    rng = max(h - l, 1e-12)
    body = abs(c - o)
    if vol < av * 1.2:
        return 0
    if c >= o:
        return 4 if body / rng > 0.55 else 2
    return 3 if body / rng > 0.55 else 1
STRATEGY_SLUG = "tv-cmb-kvo-d3f7a"


class CmbKvoD3f7aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rev_len: PositiveInt = 14
    rev_k: PositiveInt = 1
    rev_d: PositiveInt = 3
    rev_level: PositiveFloat = 50.0
    kvo_trig: PositiveInt = 13
    kvo_fast: PositiveInt = 34
    kvo_slow: PositiveInt = 55
    reverse: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class CmbKvoD3f7a(Strategy):
    def __init__(self, config: CmbKvoD3f7aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=250)
        self._highs: deque[float] = deque(maxlen=250)
        self._lows: deque[float] = deque(maxlen=250)
        self._vols: deque[float] = deque(maxlen=250)
        self._rev_pos = 0
        self._kvo_pos = 0
        self._trend_fast = _PineEma(int(config.kvo_fast))
        self._trend_slow = _PineEma(int(config.kvo_slow))
        self._kvo_trig_ema = _PineEma(int(config.kvo_trig))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _reversal123(self, c: float) -> int:
        n = int(self.config.rev_len)
        if len(self._closes) < n + 3:
            return self._rev_pos
        hh = max(list(self._highs)[-n:])
        ll = min(list(self._lows)[-n:])
        k = 100.0 * (c - ll) / (hh - ll) if hh != ll else 50.0
        c0, c1, c2 = c, list(self._closes)[-2], list(self._closes)[-3]
        lvl = float(self.config.rev_level)
        if c2 < c1 and c0 > c1 and k > lvl:
            return 1
        if c2 > c1 and c0 < c1 and k < (100.0 - lvl):
            return -1
        return self._rev_pos

    def _kvo(self, h: float, l: float, c: float, vol: float) -> int:
        if len(self._closes) < 2:
            return self._kvo_pos
        hlc3 = (h + l + c) / 3.0
        prev_hlc3 = (list(self._highs)[-2] + list(self._lows)[-2] + list(self._closes)[-2]) / 3.0
        xtrend = vol * 100.0 if hlc3 > prev_hlc3 else -vol * 100.0
        xf = self._trend_fast.update(xtrend)
        xs = self._trend_slow.update(xtrend)
        if xf is None or xs is None:
            return self._kvo_pos
        xkvo = xf - xs
        trig = self._kvo_trig_ema.update(xkvo)
        if trig is None:
            return self._kvo_pos
        if xkvo > trig:
            return 1
        if xkvo < trig:
            return -1
        return self._kvo_pos

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = float(bar.volume)
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._vols.append(vol)
        self._rev_pos = self._reversal123(c)
        self._kvo_pos = self._kvo(h, l, c, vol)
        pos = 1 if self._rev_pos == 1 and self._kvo_pos == 1 else (-1 if self._rev_pos == -1 and self._kvo_pos == -1 else 0)
        if bool(self.config.reverse) and pos != 0:
            pos = -pos
        if pos == 1 and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif pos == -1 and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        elif pos == 0 and (self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)):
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
