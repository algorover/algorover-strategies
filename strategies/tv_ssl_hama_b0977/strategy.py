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
import math


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def donchian_mid(highs: list[float], lows: list[float], length: int) -> float | None:
    if len(highs) < length:
        return None
    return (min(lows[-length:]) + max(highs[-length:])) / 2.0


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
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
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


class _MacdHist:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return None
        macd = f - s
        sig = self._sig.update(macd)
        if sig is None:
            return None
        self.value = macd - sig
        return self.value


class _Psar:
    def __init__(self, start: float, inc: float, max_af: float) -> None:
        self.start = start
        self.inc = inc
        self.max_af = max_af
        self.af = start
        self.ep: float | None = None
        self.sar: float | None = None
        self.trend = 1

    def update(self, h: float, l: float) -> float | None:
        if self.sar is None:
            self.sar = l
            self.ep = h
            self.trend = 1
            return None
        prev_sar = self.sar
        if self.trend == 1:
            self.sar = prev_sar + self.af * (float(self.ep) - prev_sar)
            self.sar = min(self.sar, l, l)
            if h > float(self.ep):
                self.ep = h
                self.af = min(self.af + self.inc, self.max_af)
            if l < self.sar:
                self.trend = -1
                self.sar = float(self.ep)
                self.ep = l
                self.af = self.start
        else:
            self.sar = prev_sar + self.af * (float(self.ep) - prev_sar)
            self.sar = max(self.sar, h, h)
            if l < float(self.ep):
                self.ep = l
                self.af = min(self.af + self.inc, self.max_af)
            if h > self.sar:
                self.trend = 1
                self.sar = float(self.ep)
                self.ep = h
                self.af = self.start
        return self.sar
STRATEGY_SLUG = "tv-ssl-hama-b0977"


class SslHamaB0977Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ssl_len: PositiveInt = 13
    tp_rr: PositiveFloat = 1.0
    sl_buffer: PositiveFloat = 0.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SslHamaB0977(Strategy):
    def __init__(self, config: SslHamaB0977Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ssl = _Ema(int(config.ssl_len))
        self._ho = _Ema(25)
        self._hc = _Ema(20)
        self._hline = _Ema(100)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        ssl = self._ssl.update(c)
        hama_c = self._hc.update(c)
        hline = self._hline.update(c)
        self._ho.update(o)
        if ssl is None or hama_c is None or hline is None:
            return
        ssl_green = c > ssl
        hama_green = hama_c > hline
        long_c = ssl_green and hama_green and c > hama_c
        short_c = (not ssl_green) and (not hama_green) and c < hama_c
        buf = float(self.config.sl_buffer) / 100.0
        rr = float(self.config.tp_rr) / 100.0
        if long_c:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif short_c:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if long_c and self.portfolio.is_net_long(iid) and c <= hama_c:
            self.close_all_positions(iid, reduce_only=True)
        if short_c and self.portfolio.is_net_short(iid) and c >= hama_c:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_long(iid) and l <= hline * (1.0 - buf):
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and h >= hline * (1.0 + buf):
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_long(iid) and h >= c * (1.0 + rr):
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and l <= c * (1.0 - rr):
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
