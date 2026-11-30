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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    return sum(window) / length


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def donchian_mid(highs: list[float], lows: list[float], n: int) -> float | None:
    if len(highs) < n or len(lows) < n:
        return None
    return (max(highs[-n:]) + min(lows[-n:])) / 2.0


def scale_minimax(value: float, window: list[float], length: int, lo: float, hi: float) -> float:
    if len(window) < length:
        return lo
    subset = window[-length:]
    mx, mn = max(subset), min(subset)
    if mx == mn:
        return lo
    return (hi - lo) * (value - mn) / (mx - mn) + lo


def swish(x: float) -> float:
  sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))
  return x * sig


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


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum((i + 1) * window[length - 1 - i] for i in range(length)) / denom


def vwma_tail(prices: list[float], vols: list[float], length: int) -> float | None:
    if len(prices) < length:
        return None
    p = prices[-length:]
    v = vols[-length:]
    denom = sum(v)
    if denom <= 0:
        return None
    return sum(pi * vi for pi, vi in zip(p, v)) / denom


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        ef = self._fast.update(c)
        es = self._slow.update(c)
        if ef is None or es is None:
            return None, None
        self.line = ef - es
        self.signal = self._sig.update(self.line)
        return self.line, self.signal
STRATEGY_SLUG = "tv-tsi-hull-na8ed"


class TsiHullNa8edConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_len: PositiveInt = 6
    hull_keh: PositiveInt = 2
    vwma_len: PositiveInt = 2
    tsi_long: PositiveInt = 35
    tsi_short: PositiveInt = 35
    target_usd: PositiveFloat = 200.0
    stop_usd: float = -2000.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TsiHullNa8ed(Strategy):
    def __init__(self, config: TsiHullNa8edConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ohlcs: deque[tuple[float, float, float, float]] = deque(maxlen=32)
        self._pc_smooth = _Ema(int(config.tsi_long))
        self._abs_smooth = _Ema(int(config.tsi_short))
        self._sig_ema = _Ema(int(config.signal_len))
        self._prices: deque[float] = deque(maxlen=64)
        self._vols: deque[float] = deque(maxlen=64)
        self._prev_n1 = self._prev_n2 = None
        self._entry_px: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _hull_pair(self, keh: int) -> tuple[float | None, float | None]:
        half = max(1, round(keh / 2))
        sq = max(1, round(math.sqrt(keh)))
        prices = list(self._prices)
        if len(prices) < keh + 1:
            return None, None
        n2a = wma_tail(prices, half)
        nma = wma_tail(prices, keh)
        n2a1 = wma_tail(prices[:-1], half)
        nma1 = wma_tail(prices[:-1], keh)
        if n2a is None or nma is None or n2a1 is None or nma1 is None:
            return None, None
        d0, d1 = n2a - nma, n2a1 - nma1
        return wma_tail([d0], sq), wma_tail([d1], sq)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        p = (o + h + l + c) / 4.0
        vol = float(bar.volume)
        self._prices.append(p)
        self._vols.append(vol)
        self._ohlcs.append((o, h, l, c))
        if len(self._ohlcs) < 4:
            return
        prev = (self._ohlcs[-2][0] + self._ohlcs[-2][1] + self._ohlcs[-2][2] + self._ohlcs[-2][3]) / 4.0
        pc = p - prev
        ds = self._pc_smooth.update(pc)
        da = self._abs_smooth.update(abs(pc))
        if ds is None or da is None or da == 0:
            return
        tsi = 100.0 * ds / da
        sig = self._sig_ema.update(tsi)
        if sig is None:
            return
        prices = list(self._prices)
        vols = list(self._vols)
        vw = vwma_tail(prices, vols, int(self.config.vwma_len))
        vw2 = vwma_tail(prices, vols, int(self.config.vwma_len) * 2)
        n1, n2 = self._hull_pair(int(self.config.hull_keh))
        candle_buy = all(prices[i] > prices[i - 1] for i in range(-3, 0))
        candle_sell = all(prices[i] < prices[i - 1] for i in range(-3, 0))
        if n1 is None or n2 is None or vw is None or vw2 is None:
            return
        hull_buy = n1 > n2 and (self._prev_n1 is None or n1 > self._prev_n2) and vw > vw2
        hull_sell = n1 < n2 and (self._prev_n1 is None or n1 < self._prev_n2) and vw < vw2
        self._prev_n1, self._prev_n2 = n1, n2
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            if tsi > sig and candle_buy and hull_buy:
                self._open(c, OrderSide.BUY)
            elif tsi < sig and candle_sell and hull_sell:
                self._open(c, OrderSide.SELL)
        elif not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and self._entry_pnl(iid, c) is not None:
            pnl = self._entry_pnl(iid, c)
            if pnl >= float(self.config.target_usd) or pnl <= float(self.config.stop_usd):
                self.close_all_positions(iid, reduce_only=True)
                self._entry_px = None

    def _entry_pnl(self, iid: InstrumentId, mark: float) -> float | None:
        if self._entry_px is None:
            return None
        if not (self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)):
            return None
        pos = self.portfolio.net_position(iid)
        if pos is None:
            return None
        qty = float(pos)
        return (mark - self._entry_px) * qty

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
            self._entry_px = price
            self.submit_order(self.order_factory.market(self.config.instrument_id, side, qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(self, reason=str(exc))
