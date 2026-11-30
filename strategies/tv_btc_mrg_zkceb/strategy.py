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
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def wma_tail(values: deque[float], length: int) -> float | None:
    if length <= 0 or len(values) < length:
        return None
    window = list(values)[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def hma_tail(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_tail(deque([2.0 * w_half - w_full], maxlen=4), sqrt_l)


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


class _TaSupertrend:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self.atr = _Rma(period)
        self._pc: float | None = None
        self._pu: float | None = None
        self._pl: float | None = None
        self.direction: int = 1
        self.line: float | None = None

    def update(self, h: float, l: float, c: float, src: float) -> tuple[int, int]:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        atr = self.atr.update(tr)
        self._pc = c
        prev_dir = self.direction
        if atr is None:
            return prev_dir, prev_dir
        mid = src
        up = mid - self.factor * atr
        dn = mid + self.factor * atr
        if self._pu is not None and not (up < self._pu or c > self._pu):
            up = self._pu
        if self._pl is not None and not (dn > self._pl or c < self._pl):
            dn = self._pl
        if prev_dir == 1 and c < (self._pu if self._pu is not None else up):
            self.direction = -1
        elif prev_dir == -1 and c > (self._pl if self._pl is not None else dn):
            self.direction = 1
        self.line = up if self.direction < 0 else dn
        self._pu, self._pl = up, dn
        return prev_dir, self.direction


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


def ny_hour(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).astimezone(
        ZoneInfo("America/New_York")
    )
    return dt.hour
STRATEGY_SLUG = "tv-btc-mrg-zkceb"

class BtcMrgZkcebConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_len: PositiveInt = 15
    rsi_thr: PositiveFloat = 31.0
    srsi_len: PositiveInt = 10
    srsi_smooth: PositiveInt = 4
    srsi_cap: PositiveFloat = 61.0
    sma_len: PositiveInt = 17
    dma_thr: float = -1.0
    macd_fast: PositiveInt = 11
    macd_slow: PositiveInt = 18
    macd_sig: PositiveInt = 6
    macd_thr: float = -2.0
    ema_len: PositiveInt = 100
    long_stop_pct: PositiveFloat = 0.06
    short_stop_pct: PositiveFloat = 0.08
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class BtcMrgZkceb(Strategy):
    def __init__(self, config: BtcMrgZkcebConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=400)
        self._ohlc4: deque[float] = deque(maxlen=400)
        self._rsi = _Rsi(int(config.rsi_len))
        self._macd_fast = _PineEma(int(config.macd_fast))
        self._macd_slow = _PineEma(int(config.macd_slow))
        self._macd_sig = _PineEma(int(config.macd_sig))
        self._prev_delta: float | None = None
        self._prev_rsi: float | None = None
        self._prev_threshold: float | None = None
        self._avg: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        oc4 = (o + h + l + c) / 4.0
        rsi = self._rsi.update(c)
        self._closes.append(c)
        self._ohlc4.append(oc4)
        m_line = self._macd_fast.update(c) - self._macd_slow.update(c)
        a_line = self._macd_sig.update(m_line)
        norm = sma_tail(self._ohlc4, int(self.config.sma_len))
        if rsi is None or norm is None or m_line is None or a_line is None:
            return
        delta = m_line - a_line
        threshold = c - norm
        buy = (
            self._prev_delta is not None
            and self._prev_rsi is not None
            and (
                crossed_over(self._prev_delta, float(self.config.macd_thr), delta, float(self.config.macd_thr))
                or crossed_over(self._prev_rsi, float(self.config.rsi_thr), rsi, float(self.config.rsi_thr))
            )
        )
        sell = self._prev_delta is not None and (
            crossed_under(self._prev_delta, 0.0, delta, 0.0)
            or (
                self._prev_threshold is not None
                and crossed_under(self._prev_threshold, float(self.config.dma_thr), threshold, float(self.config.dma_thr))
            )
        )
        self._prev_delta, self._prev_rsi, self._prev_threshold = delta, rsi, threshold
        if buy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
                self._avg = None
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
                self._avg = c
        if sell:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
                self._avg = None
        if self._avg and self.portfolio.is_net_long(iid) and c <= self._avg * (1 - float(self.config.long_stop_pct)):
            self.close_all_positions(iid, reduce_only=True)
            self._avg = None
        if self._avg and self.portfolio.is_net_short(iid) and c >= self._avg * (1 + float(self.config.short_stop_pct)):
            self.close_all_positions(iid, reduce_only=True)
            self._avg = None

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
