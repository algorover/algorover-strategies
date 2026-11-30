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


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.n + 1)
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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


def pivot_extreme(values: deque[float], left: int, right: int, want_high: bool) -> float | None:
    if len(values) < left + right + 1:
        return None
    vals = list(values)
    i = len(vals) - 1 - right
    if i < left:
        return None
    mid = vals[i]
    window = vals[i - left : i + right + 1]
    if want_high:
        return mid if mid == max(window) else None
    return mid if mid == min(window) else None


def stoch_k(h: float, l: float, c: float, lows: deque[float], highs: deque[float], length: int) -> float | None:
    if len(lows) < length or len(highs) < length:
        return None
    lo = min(list(lows)[-length:])
    hi = max(list(highs)[-length:])
    if hi == lo:
        return 50.0
    return 100.0 * (c - lo) / (hi - lo)


def dema_on_series(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 2:
        return None
    e1: float | None = None
    e2: float | None = None
    for c in closes:
        e1 = ema_step(e1, c, length)
        if e1 is not None:
            e2 = ema_step(e2, e1, length)
    if e1 is None or e2 is None:
        return None
    return 2 * e1 - e2


def t3_value(closes: deque[float], length: int, vf: float) -> float | None:
    if len(closes) < length * 3:
        return None

    def layer(series: list[float]) -> list[float]:
        out: list[float] = []
        e1 = e2 = None
        for x in series:
            e1 = ema_step(e1, x, length)
            if e1 is None:
                continue
            e2 = ema_step(e2, e1, length)
            if e2 is None:
                continue
            out.append(e1 * (1 + vf) - e2 * vf)
        return out

    s0 = list(closes)
    s1 = layer(s0)
    if len(s1) < length:
        return None
    s2 = layer(s1)
    if len(s2) < length:
        return None
    s3 = layer(s2)
    return s3[-1] if s3 else None
STRATEGY_SLUG = "tv-btc-slf9v"


class BtcSlf9vConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_threshold: PositiveFloat = 31.0
    rsi_length: PositiveInt = 15
    stoch_len: PositiveInt = 9
    stoch_smooth: PositiveInt = 4
    stoch_sell_threshold: PositiveFloat = 61.0
    norm_len: PositiveInt = 17
    dma_threshold: float = 0.0
    macd_fast: PositiveInt = 11
    macd_slow: PositiveInt = 18
    macd_sig_len: PositiveInt = 6
    macd_sig_threshold: float = -2.0
    long_loss_tol: PositiveFloat = 7.0
    ema_len: PositiveInt = 100
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BtcSlf9v(Strategy):
    def __init__(self, config: BtcSlf9vConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=int(config.ema_len) + 20)
        self._ohlc4: deque[float] = deque(maxlen=int(config.norm_len) + 5)
        self._ema_base = _Ema(int(config.ema_len))
        self._ema_fast = _Ema(int(config.macd_fast))
        self._ema_slow = _Ema(int(config.macd_slow))
        self._ema_macd = _Ema(int(config.macd_sig_len))
        self._rsi = _RsiWilder(int(config.rsi_length))
        self._rsi_stoch: deque[float] = deque(maxlen=int(config.stoch_len) + 5)
        self._prev_delta: float | None = None
        self._prev_rs: float | None = None
        self._prev_threshold: float | None = None
        self._entry: float | None = None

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
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        src = (o + h + l + c) / 4.0
        self._closes.append(c)
        self._ohlc4.append(src)
        self._ema_base.update(c)
        self._ema_fast.update(c)
        self._ema_slow.update(c)
        if self._ema_fast.v is None or self._ema_slow.v is None or self._ema_base.v is None:
            return
        macd = self._ema_fast.v - self._ema_slow.v
        self._ema_macd.update(macd)
        if self._ema_macd.v is None:
            return
        delta = macd - self._ema_macd.v
        rs = self._rsi.update(c)
        if rs is None:
            return
        self._rsi_stoch.append(rs)
        k = sma_tail(self._rsi_stoch, int(self.config.stoch_smooth))
        norm = sma_tail(self._ohlc4, int(self.config.norm_len))
        if k is None or norm is None:
            return
        threshold = c - norm
        iid = self.config.instrument_id
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            stop_lvl = self._entry * (1.0 - float(self.config.long_loss_tol) / 100.0)
            if l <= stop_lvl:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        buy = False
        if self._prev_delta is not None and self._prev_rs is not None:
            buy = (
                (crossed_over(self._prev_delta, float(self.config.macd_sig_threshold), delta, float(self.config.macd_sig_threshold))
                 or crossed_over(self._prev_rs, float(self.config.rsi_threshold), rs, float(self.config.rsi_threshold)))
                and k < float(self.config.stoch_sell_threshold)
            )
        sell = False
        if self._prev_delta is not None and self._prev_threshold is not None:
            sell = crossed_under(self._prev_delta, 0.0, delta, 0.0) or (
                crossed_under(self._prev_threshold, float(self.config.dma_threshold), threshold, float(self.config.dma_threshold))
                and k > float(self.config.stoch_sell_threshold)
            )
        if buy and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif sell and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._entry = None
        self._prev_delta, self._prev_rs, self._prev_threshold = delta, rs, threshold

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
