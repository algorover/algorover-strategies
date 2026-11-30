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
from datetime import datetime, timezone


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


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


class _Sma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.length:
            return None
        return sum(self.buf) / len(self.buf)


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


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + g / lo)


class _SupertrendTv:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _Atr(period)
        self._upper = 0.0
        self._lower = 0.0
        self._dir = 1

    def update(self, h: float, l: float, c: float) -> tuple[float, int] | None:
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None
        hl2 = (h + l) / 2.0
        basic_upper = hl2 + self.factor * atr
        basic_lower = hl2 - self.factor * atr
        if self._dir == -1:
            self._lower = max(basic_lower, self._lower) if self._lower else basic_lower
            if c < self._lower:
                self._dir = 1
                self._upper = basic_upper
        else:
            self._upper = min(basic_upper, self._upper) if self._upper else basic_upper
            if c > self._upper:
                self._dir = -1
                self._lower = basic_lower
        st = self._lower if self._dir == -1 else self._upper
        return st, self._dir


def _ma_on_tr(values: list[float], length: int, smoothing: str) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if smoothing == "RMA":
        r = _Rma(length)
        out = None
        for x in window:
            out = r.update(x)
        return out if out is not None else window[-1]
    if smoothing == "EMA":
        v = None
        for x in window:
            v = ema_step(v, x, length)
        return v
    if smoothing == "WMA":
        denom = length * (length + 1) / 2.0
        return sum((i + 1) * window[i] for i in range(length)) / denom
    return sum(window) / length


def in_utc_session(bar_ts_ns: int, start_h: int, start_m: int, end_h: int, end_m: int) -> bool:
    dt = datetime.fromtimestamp(bar_ts_ns / 1_000_000_000, tz=timezone.utc)
    cur = dt.hour * 60 + dt.minute
    lo = start_h * 60 + start_m
    hi = end_h * 60 + end_m
    return lo <= cur < hi
STRATEGY_SLUG = "tv-stoch-atr-e023e"


class StochAtrE023eConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_needed: bool = True
    st_atr_period: PositiveInt = 10
    st_factor: PositiveFloat = 3.0
    ema_period: PositiveInt = 200
    stoch_len: PositiveInt = 14
    stoch_k_smooth: PositiveInt = 3
    stoch_d_smooth: PositiveInt = 3
    atr_ma_len: PositiveInt = 12
    atr_ma_mult: PositiveFloat = 1.5
    atr_smooth: str = "SMA"
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StochAtrE023e(Strategy):
    def __init__(self, config: StochAtrE023eConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self._trs: list[float] = []
        self._raw_k: list[float] = []
        self._st = _SupertrendTv(float(config.st_factor), int(config.st_atr_period))
        self._ema = _Ema(int(config.ema_period))
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._take_price: float | None = None
        self._be_armed = False
        self._bars_since_entry = 0
        self._pc_tr: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _stoch(self, c: float) -> tuple[float | None, float | None]:
        n = int(self.config.stoch_len)
        if len(self._closes) < n:
            return None, None
        hh, ll = max(self._highs[-n:]), min(self._lows[-n:])
        k = 50.0 if hh == ll else 100.0 * (c - ll) / (hh - ll)
        self._raw_k.append(k)
        ks = sma_tail(self._raw_k, int(self.config.stoch_k_smooth))
        kd = sma_tail(self._raw_k, int(self.config.stoch_d_smooth))
        return ks, kd

    def _bands(self, h: float, l: float, c: float) -> tuple[float | None, float | None]:
        if self._pc_tr is None:
            self._pc_tr = c
            return None, None
        tr = max(h - l, abs(h - self._pc_tr), abs(l - self._pc_tr))
        self._pc_tr = c
        self._trs.append(tr)
        m = _ma_on_tr(self._trs, int(self.config.atr_ma_len), str(self.config.atr_smooth))
        if m is None:
            return None, None
        off = m * float(self.config.atr_ma_mult)
        return h + off, l - off

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        st_out = self._st.update(h, l, c)
        ema = self._ema.update(c)
        sk, _ = self._stoch(c)
        x_hi, x_lo = self._bands(h, l, c)
        if st_out is None or ema is None or sk is None:
            return
        _, direction = st_out
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            self._bars_since_entry += 1
            if x_lo is not None and not self._be_armed and h >= self._entry + (self._entry - x_lo):
                self._be_armed = True
                self._stop_price = self._entry
            stop = self._stop_price if self._stop_price is not None else (x_lo if x_lo is not None else c * 0.98)
            take = self._take_price
            if take is not None and h >= take:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
                self._be_armed = False
            elif l <= stop:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
                self._be_armed = False
        elif self.portfolio.is_net_short(iid) and self._entry is not None:
            self._bars_since_entry += 1
            if x_hi is not None and not self._be_armed and l <= self._entry - (x_hi - self._entry):
                self._be_armed = True
                self._stop_price = self._entry
            stop = self._stop_price if self._stop_price is not None else (x_hi if x_hi is not None else c * 1.02)
            take = self._take_price
            if take is not None and l <= take:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
                self._be_armed = False
            elif h >= stop:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._take_price = None
                self._be_armed = False
        if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            return
        use_ema = bool(self.config.ema_needed)
        short_sig = direction == 1 and sk > 80.0 and (not use_ema or h < ema)
        long_sig = direction == -1 and sk < 20.0 and (not use_ema or l > ema)
        if short_sig:
            self._open(c, OrderSide.SELL)
            self._entry = c
            self._be_armed = False
            self._bars_since_entry = 0
            if x_hi is not None:
                self._stop_price = x_hi
                self._take_price = c - (x_hi - c) * 2.0
        elif long_sig:
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._be_armed = False
            self._bars_since_entry = 0
            if x_lo is not None:
                self._stop_price = x_lo
                self._take_price = c + (c - x_lo) * 2.0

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
