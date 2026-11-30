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



class _Atr:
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


def stdev_tail(vals: deque[float], length: int) -> float | None:
    if len(vals) < length:
        return None
    window = list(vals)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class _LuxIchi:
    """Stateful LuxAlgo-style avg() line (SuperIchi)."""

    def __init__(self, length: int, mult: float) -> None:
        self._atr = _Atr(length)
        self._mult = mult
        self._upper: float | None = None
        self._lower: float | None = None
        self._os = 0
        self._max: float | None = None
        self._min: float | None = None
        self.value: float | None = None
        self._prev_src: float | None = None

    def update(self, src: float, hl2: float, h: float, l: float, c: float) -> float | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            self._prev_src = src
            return None
        band = atr * self._mult
        up = hl2 + band
        dn = hl2 - band
        if self._upper is None:
            self._upper, self._lower = up, dn
        else:
            prev_src = self._prev_src if self._prev_src is not None else src
            self._upper = min(up, self._upper) if prev_src < self._upper else up
            self._lower = max(dn, self._lower) if prev_src > self._lower else dn
        prev_os = self._os
        if src > self._upper:
            self._os = 1
        elif src < self._lower:
            self._os = 0
        spt = self._lower if self._os == 1 else self._upper
        crossed = (prev_src <= spt < src) or (prev_src >= spt > src)
        if crossed:
            self._max = max(src, self._max if self._max is not None else src)
            self._min = min(src, self._min if self._min is not None else src)
        elif self._os == 1:
            self._max = max(src, self._max if self._max is not None else src)
        else:
            self._min = min(src, self._min if self._min is not None else src)
        if self._max is None or self._min is None:
            self._prev_src = src
            return None
        self.value = (self._max + self._min) / 2.0
        self._prev_src = src
        return self.value

STRATEGY_SLUG = "tv-patient-trend-3oeut"


class PatientTrend3oeutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 21
    ema_long: PositiveInt = 55
    cci_len: PositiveInt = 20
    atr_len: PositiveInt = 55
    atr_mult: PositiveFloat = 5.0
    use_wicks: bool = True
    spread: PositiveFloat = 0.0002
    static_target: PositiveFloat = 400.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class PatientTrend3oeut(Strategy):
    def __init__(self, config: PatientTrend3oeutConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=300)
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._ema_s: float | None = None
        self._ema_l: float | None = None
        self._dir = 1
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._atr = _Atr(int(config.atr_len))
        self._stop_snap: float | None = None
        self._entry: float | None = None
        self._target: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _cci(self) -> float | None:
        ma = sma_tail(self._closes, int(self.config.cci_len))
        dev = stdev_tail(self._closes, int(self.config.cci_len))
        if ma is None or dev is None or dev == 0:
            return None
        return (self._closes[-1] - ma) / (0.015 * dev)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        prev_c = self._closes[-1] if self._closes else None
        prev_h = self._highs[-1] if self._highs else h
        prev_l = self._lows[-1] if self._lows else l
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._ema_s = ema_step(self._ema_s, c, int(self.config.ema_short))
        self._ema_l = ema_step(self._ema_l, c, int(self.config.ema_long))
        atr = self._atr.update(h, l, c)
        if atr is None or self._ema_s is None or self._ema_l is None or prev_c is None:
            return
        hl2 = (h + l) / 2.0
        long_stop = hl2 - float(self.config.atr_mult) * atr
        short_stop = hl2 + float(self.config.atr_mult) * atr
        prev_ls = self._long_stop if self._long_stop is not None else long_stop
        prev_ss = self._short_stop if self._short_stop is not None else short_stop
        ref_l = prev_l if self.config.use_wicks else prev_c
        ref_h = prev_h if self.config.use_wicks else prev_c
        long_stop = max(long_stop, prev_ls) if ref_l > prev_ls else long_stop
        short_stop = min(short_stop, prev_ss) if ref_h < prev_ss else short_stop
        self._long_stop, self._short_stop = long_stop, short_stop
        ref = l if self.config.use_wicks else c
        ref2 = h if self.config.use_wicks else c
        if self._dir == -1 and ref2 > prev_ss:
            self._dir = 1
        elif self._dir == 1 and ref < prev_ls:
            self._dir = -1
        cci = self._cci()
        if cci is None:
            return
        iid = self.config.instrument_id
        if self._entry is not None and self._stop_snap is not None and self._target is not None:
            if self.portfolio.is_net_long(iid) and (l <= self._stop_snap or c >= self._target):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_snap = self._target = None
            elif self.portfolio.is_net_short(iid) and (h >= self._stop_snap or c <= self._target):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_snap = self._target = None
        uptrend = self._ema_s > self._ema_l and self._dir == 1
        downtrend = self._ema_s < self._ema_l and self._dir == -1
        long_sig = uptrend and -140.0 < cci <= -100.0
        short_sig = downtrend and 100.0 <= cci < 140.0
        spread = float(self.config.spread)
        if long_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_snap = long_stop - spread
            self._entry = c
            self._target = c + float(self.config.static_target)
            self._open(c, OrderSide.BUY)
        elif short_sig and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._stop_snap = short_stop + spread
            self._entry = c
            self._target = c - float(self.config.static_target)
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
