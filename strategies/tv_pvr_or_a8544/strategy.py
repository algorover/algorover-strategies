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
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt


def utc_minutes(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour * 60 + dt.minute


def utc_day_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d")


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


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._avg_g = self._avg_l = 0.0
        self._warm = 0
        self.v: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        g, l = max(ch, 0.0), max(-ch, 0.0)
        if self._warm < self.n:
            self._avg_g += g
            self._avg_l += l
            self._warm += 1
            if self._warm < self.n:
                return None
            self._avg_g /= self.n
            self._avg_l /= self.n
        else:
            self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
            self._avg_l = (self._avg_l * (self.n - 1) + l) / self.n
        if self._avg_l == 0:
            self.v = 100.0
        else:
            rs = self._avg_g / self._avg_l
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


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


def donchian_mid(highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n or len(lows) < n:
        return None
    return (max(highs[-n:]) + min(lows[-n:])) / 2.0


class _Butter2Pole:
    def __init__(self, period: int) -> None:
        om = math.tan(math.pi / float(period))
        n = 1.0 / (1.0 + math.sqrt(2.0) * om + om * om)
        self.b0 = (om * om) * n
        self.b1 = 2.0 * self.b0
        self.b2 = self.b0
        self.a1 = 2.0 * (om * om - 1.0) * n
        self.a2 = (1.0 - math.sqrt(2.0) * om + om * om) * n
        self._x1: float | None = None
        self._x2: float | None = None
        self._y1: float | None = None
        self._y2: float | None = None
        self.y: float | None = None

    def update(self, x: float) -> float:
        x1 = self._x1 if self._x1 is not None else x
        x2 = self._x2 if self._x2 is not None else x
        y1 = self._y1 if self._y1 is not None else x
        y2 = self._y2 if self._y2 is not None else x
        y = self.b0 * x + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2
        self._x2, self._x1 = x1, x
        self._y2, self._y1 = y1, y
        self.y = y
        return y


class _WtUndr:
    def __init__(self, n1: int, n2: int, sig_len: int) -> None:
        self._esa = _Ema(n1)
        self._de = _Ema(n1)
        self._tci = _Ema(n2)
        self._sig_hist: deque[float] = deque(maxlen=sig_len)
        self.wt1 = 0.0
        self.wt2 = 0.0
        self._wt1_prev = 0.0
        self._wt2_prev = 0.0

    def update(self, src: float) -> tuple[float, float, float, float]:
        esa = self._esa.update(src)
        if esa is None:
            return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev
        de = self._de.update(abs(src - esa))
        if de is None or de <= 0:
            return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev
        ci = (src - esa) / (0.015 * de)
        tci = self._tci.update(ci)
        if tci is None:
            return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev
        self._wt1_prev, self._wt2_prev = self.wt1, self.wt2
        self.wt1 = tci
        self._sig_hist.append(tci)
        if len(self._sig_hist) >= 3:
            self.wt2 = sum(list(self._sig_hist)) / len(self._sig_hist)
        return self.wt1, self.wt2, self._wt1_prev, self._wt2_prev


def zlema_step(prev: float | None, src: float, lag_src: float, n: int) -> float:
    x = src + (src - lag_src)
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


def in_session_king(etm: int, use_london: bool, use_ny_am: bool, use_ny_pm: bool) -> bool:
    london = use_london and 345 <= etm < 585
    ny_am = use_ny_am and 720 <= etm < 960
    ny_pm = use_ny_pm and 1140 <= etm < 1260
    return london or ny_am or ny_pm
STRATEGY_SLUG = "tv-pvr-or-a8544"


class PvrOrA8544Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    body_atr_min: PositiveFloat = 0.20
    impulse_atr_mult: PositiveFloat = 0.30
    confirm_frac: PositiveFloat = 0.0025
    tp_frac: PositiveFloat = 0.00625
    sl_frac: PositiveFloat = 0.00125
    zone_life: PositiveInt = 80
    setup_life: PositiveInt = 30
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 0.35
    max_equivalent_leverage: PositiveFloat = 10.0


class PvrOrA8544(Strategy):
    def __init__(self, config: PvrOrA8544Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._opens: deque[float] = deque(maxlen=8)
        self._highs: deque[float] = deque(maxlen=8)
        self._lows: deque[float] = deque(maxlen=8)
        self._closes: deque[float] = deque(maxlen=8)
        self._atr = _Atr(int(config.atr_period))
        self._bar_idx = 0
        self._blue_top: float | None = None
        self._blue_bot: float | None = None
        self._blue_created: int | None = None
        self._blue_used = False
        self._red_top: float | None = None
        self._red_bot: float | None = None
        self._red_created: int | None = None
        self._red_used = False
        self._armed_side = 0
        self._armed_trigger: float | None = None
        self._armed_bar: int | None = None
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        self._bar_idx += 1
        atr = self._atr.update(h, l, c)
        if atr is None or len(self._closes) < 4:
            return
        c3o, c3c = self._opens[-4], self._closes[-4]
        h3, l3 = self._highs[-4], self._lows[-4]
        body = abs(c3c - c3o)
        atr3 = atr
        post_high = max(h, self._highs[-2], self._highs[-3])
        post_low = min(l, self._lows[-2], self._lows[-3])
        bull_impulse = post_high - h3
        bear_impulse = l3 - post_low
        if c3c < c3o and body >= atr3 * float(self.config.body_atr_min) and bull_impulse >= atr3 * float(self.config.impulse_atr_mult):
            self._blue_top, self._blue_bot = h3, l3
            self._blue_created = self._bar_idx
            self._blue_used = False
        if c3c > c3o and body >= atr3 * float(self.config.body_atr_min) and bear_impulse >= atr3 * float(self.config.impulse_atr_mult):
            self._red_top, self._red_bot = h3, l3
            self._red_created = self._bar_idx
            self._red_used = False
        if self._blue_created is not None and self._bar_idx - self._blue_created > int(self.config.zone_life):
            self._blue_top = self._blue_bot = None
        if self._red_created is not None and self._bar_idx - self._red_created > int(self.config.zone_life):
            self._red_top = self._red_bot = None
        if self._blue_bot is not None and c < self._blue_bot:
            self._blue_top = self._blue_bot = None
            self._blue_used = True
        if self._red_top is not None and c > self._red_top:
            self._red_top = self._red_bot = None
            self._red_used = True
        flat = (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        touch_blue = self._blue_top is not None and l <= self._blue_top and h >= (self._blue_bot or l)
        touch_red = self._red_bot is not None and h >= self._red_bot and l <= (self._red_top or h)
        if flat and self._armed_side == 0:
            if touch_blue and not self._blue_used:
                self._armed_side = 1
                self._armed_trigger = self._blue_top + c * float(self.config.confirm_frac)
                self._armed_bar = self._bar_idx
            elif touch_red and not self._red_used:
                self._armed_side = -1
                self._armed_trigger = self._red_bot - c * float(self.config.confirm_frac)
                self._armed_bar = self._bar_idx
        if self._armed_side != 0 and self._armed_bar is not None and self._bar_idx - self._armed_bar > int(self.config.setup_life):
            self._armed_side = 0
            self._armed_trigger = self._armed_bar = None
        if flat and self._armed_side == 1 and self._armed_bar is not None and self._bar_idx > self._armed_bar and self._armed_trigger is not None and h >= self._armed_trigger:
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._stop_price = c * (1.0 - float(self.config.sl_frac))
            self._take_price = c * (1.0 + float(self.config.tp_frac))
            self._armed_side = 0
            self._blue_used = True
        elif flat and self._armed_side == -1 and self._armed_bar is not None and self._bar_idx > self._armed_bar and self._armed_trigger is not None and l <= self._armed_trigger:
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._stop_price = c * (1.0 + float(self.config.sl_frac))
            self._take_price = c * (1.0 - float(self.config.tp_frac))
            self._armed_side = 0
            self._red_used = True
        if self.portfolio.is_net_long(iid) and self._stop_price is not None and self._take_price is not None:
            if l <= self._stop_price or h >= self._take_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
        if self.portfolio.is_net_short(iid) and self._stop_price is not None and self._take_price is not None:
            if h >= self._stop_price or l <= self._take_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None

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
