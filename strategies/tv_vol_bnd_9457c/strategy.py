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

from nautilus_trader.config import PositiveFloat, PositiveInt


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


def pivot_high_at(highs: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(highs) < need:
        return None
    idx = -(right + 1)
    pivot = highs[idx]
    end = idx + right + 1
    window = highs[idx - left :] if end == 0 else highs[idx - left : end]
    if not window:
        return None
    if pivot >= max(window):
        return pivot
    return None


def pivot_low_at(lows: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(lows) < need:
        return None
    idx = -(right + 1)
    pivot = lows[idx]
    end = idx + right + 1
    window = lows[idx - left :] if end == 0 else lows[idx - left : end]
    if not window:
        return None
    if pivot <= min(window):
        return pivot
    return None


def dev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return sum(abs(x - m) for x in window) / length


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


class _ProfitMaxState:
    def __init__(self, factor: float, pd: int) -> None:
        self.factor = factor
        self.atr = _AtrRma(pd)
        self.trend_up = 0.0
        self.trend_down = 0.0
        self.trend = 1
        self._prev_close: float | None = None

    def step(self, h: float, l: float, c: float) -> int:
        src = (h + l) / 2.0
        atr = self.atr.update(h, l, c)
        if atr is None or self._prev_close is None:
            self._prev_close = c
            return self.trend
        up = src - self.factor * atr
        dn = src + self.factor * atr
        up1, dn1 = self.trend_up, self.trend_down
        if self._prev_close > up1:
            up = max(up, up1)
        if self._prev_close < dn1:
            dn = min(dn, dn1)
        if c > dn1:
            self.trend = 1
        elif c < up1:
            self.trend = -1
        self.trend_up, self.trend_down = up, dn
        self._prev_close = c
        return self.trend
STRATEGY_SLUG = "tv-vol-bnd-9457c"


class VolBnd9457cConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_len: PositiveInt = 7
    inner_mult: PositiveFloat = 1.0
    outer_mult: PositiveFloat = 2.0
    profit_mult: PositiveFloat = 1.15
    loss_mult: PositiveFloat = 0.65
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class VolBnd9457c(Strategy):
    def __init__(self, config: VolBnd9457cConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._chg_hist: deque[float] = deque(maxlen=128)
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _stdev_tail(self, values: deque[float], n: int) -> float | None:
        if len(values) < n:
            return None
        w = list(values)[-n:]
        m = sum(w) / n
        var = sum((x - m) ** 2 for x in w) / n
        return var ** 0.5

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        prev = self._closes[-1] if self._closes else None
        self._closes.append(c)
        if prev is None or prev == 0:
            return
        chg = (c - prev) / prev * 100.0
        self._chg_hist.append(chg)
        ml = int(self.config.ma_len)
        ma = sma_tail(self._chg_hist, ml)
        sd = self._stdev_tail(self._chg_hist, ml)
        if ma is None or sd is None:
            return
        upper1 = ma + float(self.config.inner_mult) * sd
        lower1 = ma - float(self.config.inner_mult) * sd
        upper2 = ma + float(self.config.outer_mult) * sd
        lower2 = ma - float(self.config.outer_mult) * sd
        closes = list(self._closes)
        if len(closes) < 51:
            return
        sma50 = sum(closes[-50:]) / 50.0
        prev_c = closes[-2]
        low7 = min(closes[-7:])
        high7 = max(closes[-7:])
        long_f = chg <= lower1 and chg > lower2 and prev_c > sma50 and c > low7
        short_f = chg >= upper1 and chg < upper2 and prev_c < sma50 and c < high7
        if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and self._stop_price and self._take_price:
            if self.portfolio.is_net_long(iid) and (l <= self._stop_price or h >= self._take_price):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
            if self.portfolio.is_net_short(iid) and (h >= self._stop_price or l <= self._take_price):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
        if long_f and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            risk = (h - l) / 7.0
            self._entry = c
            self._stop_price = c - risk * float(self.config.loss_mult)
            self._take_price = c + risk * float(self.config.profit_mult)
            self._open(c, OrderSide.BUY)
        if short_f and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            risk = (h - l) / 7.0
            self._entry = c
            self._stop_price = c + risk * float(self.config.loss_mult)
            self._take_price = c - risk * float(self.config.profit_mult)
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
