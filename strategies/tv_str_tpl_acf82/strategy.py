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


def dev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return sum(abs(x - m) for x in window) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    import math

    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    diff = [2.0 * w_half - w_full]
    return wma_tail(diff, sqrt_l)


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


class _EmaState:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = x
            return x
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * x + (1.0 - alpha) * self.value
        return self.value


class _StState:
    def __init__(self, factor: float, atr_n: int) -> None:
        self.factor = factor
        self.atr = _AtrRma(atr_n)
        self.up = 0.0
        self.dn = 0.0
        self.trend = -1
        self.line = 0.0
        self._prev_close: float | None = None
        self._prev_trend = -1

    def step(self, h: float, l: float, c: float) -> tuple[float, int, bool, bool]:
        atr = self.atr.update(h, l, c)
        src = (h + l) / 2.0
        if atr is None or self._prev_close is None:
            self._prev_close = c
            return self.line, self.trend, False, False
        up = src - self.factor * atr
        dn = src + self.factor * atr
        up1, dn1 = self.up, self.dn
        if self._prev_close > up1:
            up = max(up, up1)
        if self._prev_close < dn1:
            dn = min(dn, dn1)
        self._prev_trend = self.trend
        if c > dn1:
            self.trend = 1
        elif c < up1:
            self.trend = -1
        self.line = self.up if self.trend == 1 else self.dn
        bull_flip = self._prev_trend == -1 and self.trend == 1
        bear_flip = self._prev_trend == 1 and self.trend == -1
        self.up, self.dn = up, dn
        self._prev_close = c
        return self.line, self.trend, bull_flip, bear_flip


def cci_value(closes: list[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = closes[-length:]
    src = window[-1]
    ma = sum(window) / length
    dev = dev_tail(window, length)
    if dev is None or dev == 0:
        return None
    return (src - ma) / (0.015 * dev)
STRATEGY_SLUG = "tv-str-tpl-acf82"


class StrTplAcf82Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    week_bar_type: BarType = BarType.from_str("BTCUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL")
    htf_ma_len: PositiveInt = 20
    atr_len: PositiveInt = 16
    atr_mult: PositiveFloat = 3.0
    use_hl_band: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StrTplAcf82(Strategy):
    def __init__(self, config: StrTplAcf82Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._st = _StState(float(config.atr_mult), int(config.atr_len))
        self._w_closes: deque[float] = deque(maxlen=64)
        self._w_highs: deque[float] = deque(maxlen=64)
        self._w_lows: deque[float] = deque(maxlen=64)
        self._ma = 0.0
        self._ma_hi = 0.0
        self._ma_lo = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.request_bars(self.config.week_bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)
        self.subscribe_bars(self.config.week_bar_type)

    def _refresh_htf(self) -> None:
        ln = int(self.config.htf_ma_len)
        c = hma_tail(list(self._w_closes), ln)
        hi = hma_tail(list(self._w_highs), ln)
        lo = hma_tail(list(self._w_lows), ln)
        if c is not None:
            self._ma = c
        if hi is not None:
            self._ma_hi = hi
        if lo is not None:
            self._ma_lo = lo

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        iid = self.config.instrument_id
        if bar.bar_type == self.config.week_bar_type:
            c = bar.close.as_double()
            h = bar.high.as_double()
            l = bar.low.as_double()
            self._w_closes.append(c)
            self._w_highs.append(h)
            self._w_lows.append(l)
            self._refresh_htf()
            return
        if bar.bar_type != self.config.bar_type:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        line, trend, bull_flip, bear_flip = self._st.step(h, l, c)
        ref = self._ma_hi if self.config.use_hl_band else self._ma
        ref_lo = self._ma_lo if self.config.use_hl_band else self._ma
        if bull_flip and c > ref:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if bear_flip and c < ref_lo:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and (bear_flip or (not self.config.use_hl_band and c < line)):
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and (bull_flip or (not self.config.use_hl_band and c > line)):
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_long(iid) and l <= line:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and h >= line:
            self.close_all_positions(iid, reduce_only=True)

    def _open(self, price: float, side: OrderSide, fraction_scale: float = 1.0) -> None:
        if self.instrument is None:
            return
        try:
            snap = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price
            )
            cfg = self.config
            of = min(1.0, max(0.0, float(cfg.order_fraction) * fraction_scale))
            d = capital_fraction_decision(
                initial_capital=cfg.initial_capital,
                leverage=cfg.leverage,
                order_fraction=of,
                max_total_exposure_fraction=cfg.max_total_exposure_fraction,
                max_equivalent_leverage=cfg.max_equivalent_leverage,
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
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=exc,
            )
