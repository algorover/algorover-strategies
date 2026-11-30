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


def rsi_from_closes(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    window = list(closes)[-(length + 1) :]
    gains = losses = 0.0
    for i in range(1, len(window)):
        d = window[i] - window[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - (100.0 / (1.0 + rs))


def stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    h = max(list(highs)[-length:])
    lo = min(list(lows)[-length:])
    c = closes[-1]
    if h == lo:
        return 50.0
    return 100.0 * (c - lo) / (h - lo)

STRATEGY_SLUG = "tv-macd-rsi-stoch-6ace"


class MacdRsiStoch6aceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma: PositiveInt = 12
    slow_ma: PositiveInt = 26
    signal_len: PositiveInt = 9
    stoch_len: PositiveInt = 14
    stoch_smooth: PositiveInt = 3
    rsi_len: PositiveInt = 14
    atr_len: PositiveInt = 10
    atr_sl: PositiveFloat = 2.0
    atr_tp: PositiveFloat = 6.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MacdRsiStoch6ace(Strategy):
    def __init__(self, config: MacdRsiStoch6aceConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=400)
        self._highs: deque[float] = deque(maxlen=400)
        self._lows: deque[float] = deque(maxlen=400)
        self._macd = None
        self._signal = None
        self._k = None
        self._atr = None
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _ema_list(self, values: list[float], length: int) -> float | None:
        ema = None
        for v in values:
            ema = ema_step(ema, v, length)
        return ema

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        closes = list(self._closes)
        if len(closes) < self.config.slow_ma + self.config.signal_len:
            return
        fast = self._ema_list(closes, self.config.fast_ma)
        slow = self._ema_list(closes, self.config.slow_ma)
        if fast is None or slow is None:
            return
        macd = fast - slow
        macd_hist = [self._macd, macd]
        signal = ema_step(self._signal, macd, self.config.signal_len)
        self._macd = macd
        self._signal = signal
        if signal is None:
            return
        ll = list(self._lows)
        hh = list(self._highs)
        sk = stoch_k(deque(hh), deque(ll), self._closes, self.config.stoch_len)
        if sk is None:
            return
        self._k = sma_tail(deque([sk]), self.config.stoch_smooth) or sk
        rsi = rsi_from_closes(self._closes, self.config.rsi_len)
        if rsi is None:
            return
        tr = h - l
        if len(self._closes) >= 2:
            prev_c = self._closes[-2]
            tr = max(tr, abs(h - prev_c), abs(l - prev_c))
        atr = ema_step(self._atr, tr, self.config.atr_len)
        self._atr = atr
        if atr is None:
            return
        iid = self.config.instrument_id
        entry = self._entry
        long_cond = macd > signal and self._k > 50 and rsi > 50
        short_cond = macd < signal and self._k < 50 and rsi < 50
        if self.portfolio.is_net_long(iid) and entry is not None:
            if macd < signal or c < entry - atr * self.config.atr_sl or c > entry + atr * self.config.atr_tp:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        elif self.portfolio.is_net_short(iid) and entry is not None:
            if macd > signal or c > entry + atr * self.config.atr_sl or c < entry - atr * self.config.atr_tp:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        if long_cond and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._entry = c
        elif short_cond and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._entry = c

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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
