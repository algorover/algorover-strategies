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
STRATEGY_SLUG = "tv-st-bb-5a8fc"


class StBb5a8fcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_atr: PositiveInt = 10
    st_mult: PositiveFloat = 3.0
    bb_period: PositiveInt = 50
    bb_mult: PositiveFloat = 2.0
    sl_atr_mult: PositiveFloat = 1.5
    rr_ratio: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StBb5a8fc(Strategy):
    def __init__(self, config: StBb5a8fcConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._st = _SupertrendTv(float(config.st_mult), int(config.st_atr))
        self._atr14 = _Atr(14)
        self._closes: deque[float] = deque(maxlen=200)
        self._stop_price = self._tp_price = None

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
        self._closes.append(c)
        atr = self._atr14.update(h, l, c)
        bb_mid = sma_tail(list(self._closes), int(self.config.bb_period))
        _, prev_dir, cur_dir = self._st.update(h, l, c)
        if atr is None or bb_mid is None:
            return
        st_up = cur_dir == -1 and prev_dir == 1
        st_down = cur_dir == 1 and prev_dir == -1
        if self.portfolio.is_net_long(iid):
            if (c <= (self._stop_price or 0)) or (self._tp_price and c >= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        elif self.portfolio.is_net_short(iid):
            if (c >= (self._stop_price or 1e18)) or (self._tp_price and c <= self._tp_price):
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = self._tp_price = None
        if st_up and c > bb_mid and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            sl = c - atr * float(self.config.sl_atr_mult)
            self._stop_price = sl
            self._tp_price = c + (c - sl) * float(self.config.rr_ratio)
            self._open(c, OrderSide.BUY)
        elif st_down and c < bb_mid and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            sl = c + atr * float(self.config.sl_atr_mult)
            self._stop_price = sl
            self._tp_price = c - (sl - c) * float(self.config.rr_ratio)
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
