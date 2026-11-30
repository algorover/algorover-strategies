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


def _wma(vals: list[float], length: int) -> float | None:
    if len(vals) < length:
        return None
    window = vals[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def _hma_from_series(vals: list[float], period: int) -> float | None:
    half = max(1, period // 2)
    sqrt_l = max(1, int(round(period**0.5)))
    if len(vals) < period:
        return None
    raw: list[float] = []
    for end in range(period, len(vals) + 1):
        prefix = vals[:end]
        wh = _wma(prefix, half)
        wf = _wma(prefix, period)
        if wh is None or wf is None:
            return None
        raw.append(2.0 * wh - wf)
    if len(raw) < sqrt_l:
        return None
    return _wma(raw, sqrt_l)

STRATEGY_SLUG = "tv-ma-swing-6d7de"


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tr: deque[float] = deque(maxlen=n)
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        self._tr.append(tr)
        if len(self._tr) < self.n:
            return None
        if self.v is None:
            self.v = sum(self._tr) / self.n
        else:
            self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


def _wma_vals(vals: list[float], length: int) -> float | None:
    if len(vals) < length:
        return None
    window = vals[-length:]
    weights = range(1, length + 1)
    return sum(v * w for v, w in zip(window, weights)) / sum(weights)


def _ma(kind: str, vals: list[float], length: int) -> float | None:
    if kind == "SMA":
        return sma_tail(deque(vals), length)
    if kind == "WMA":
        return _wma_vals(vals, length)
    return ema_step(None, vals[-1], length) if len(vals) >= length else None


class MaSwing6d7deConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = False
    ma_fast_len: PositiveInt = 5
    ma_med_len: PositiveInt = 10
    ma_slow_len: PositiveInt = 50
    enable_slow: bool = True
    enable_macd: bool = True
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    max_bars: PositiveInt = 8
    enable_cross_exit: bool = True
    atr_len: PositiveInt = 14
    atr_sl_mult: PositiveFloat = 1.4
    atr_tp_mult: PositiveFloat = 3.2
    warmup_days: PositiveInt = 260
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MaSwing6d7de(Strategy):
    def __init__(self, config: MaSwing6d7deConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=1200)
        self._fast = _Atr(config.atr_len)
        self._entry_atr: float | None = None
        self._bars_in = 0
        self._prev_fast: float | None = None
        self._prev_med: float | None = None
        self._slow_ma: float | None = None
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._sig: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._closes.append(c)
        vals = list(self._closes)
        fast = ema_step(self._prev_fast, c, self.config.ma_fast_len)
        med = ema_step(self._prev_med, c, self.config.ma_med_len)
        slow = ema_step(self._slow_ma, c, self.config.ma_slow_len)
        self._slow_ma = slow
        if fast is None or med is None:
            self._prev_fast, self._prev_med = fast, med
            return
        prev_f, prev_m = self._prev_fast, self._prev_med
        self._prev_fast, self._prev_med = fast, med
        long_cross = prev_f is not None and prev_m is not None and crossed_over(prev_f, prev_m, fast, med)
        short_cross = prev_f is not None and prev_m is not None and crossed_under(prev_f, prev_m, fast, med)
        self._ema_fast = ema_step(self._ema_fast, c, self.config.macd_fast)
        self._ema_slow = ema_step(self._ema_slow, c, self.config.macd_slow)
        macd_ok_long = macd_ok_short = True
        if self.config.enable_macd and self._ema_fast is not None and self._ema_slow is not None:
            macd = self._ema_fast - self._ema_slow
            self._sig = ema_step(self._sig, macd, self.config.macd_signal)
            if self._sig is not None:
                macd_ok_long = macd > self._sig
                macd_ok_short = macd < self._sig
        slow_ok_long = c > slow if self.config.enable_slow and slow is not None else True
        slow_ok_short = c < slow if self.config.enable_slow and slow is not None else True
        atr = self._fast.update(h, l, c)
        iid = self.config.instrument_id
        enter_long = self.config.enable_long and long_cross and slow_ok_long and macd_ok_long and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        enter_short = self.config.enable_short and short_cross and slow_ok_short and macd_ok_short and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))
        if enter_long:
            self._open(c, OrderSide.BUY)
            self._entry_atr = atr
            self._bars_in = 0
        elif enter_short:
            self._open(c, OrderSide.SELL)
            self._entry_atr = atr
            self._bars_in = 0
        if self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid):
            self._bars_in += 1
            entry = self._closes[-2] if len(self._closes) > 1 else c
            atr_e = self._entry_atr or atr or 1.0
            if self.config.enable_cross_exit and ((self.portfolio.is_net_long(iid) and short_cross) or (self.portfolio.is_net_short(iid) and long_cross)):
                self.close_all_positions(iid, reduce_only=True)
            elif self._bars_in >= self.config.max_bars:
                self.close_all_positions(iid, reduce_only=True)
            elif self.portfolio.is_net_long(iid):
                if c <= entry - atr_e * self.config.atr_sl_mult or c >= entry + atr_e * self.config.atr_tp_mult:
                    self.close_all_positions(iid, reduce_only=True)
            elif self.portfolio.is_net_short(iid):
                if c >= entry + atr_e * self.config.atr_sl_mult or c <= entry - atr_e * self.config.atr_tp_mult:
                    self.close_all_positions(iid, reduce_only=True)
        else:
            self._bars_in = 0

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
