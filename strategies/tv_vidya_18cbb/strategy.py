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


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._n = 0

    def update(self, x: float) -> float | None:
        self._n += 1
        if self.v is None:
            if self._n < self.length:
                return None
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rsi:
    def __init__(self, length: int) -> None:
        self._up = _Rma(length)
        self._dn = _Rma(length)
        self._prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        up = self._up.update(max(ch, 0.0))
        dn = self._dn.update(max(-ch, 0.0))
        if up is None or dn is None:
            return None
        if dn == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + up / dn)


class _AtrBand617:
    """Pine v2 ATR trailing stop bands color flips for entries."""

    def __init__(self, atr_period: int, atr_mult: float, wick_len: int, b_type: int) -> None:
        self._atr = _Rma(atr_period)
        self._mult = atr_mult
        self._wick_len = wick_len
        self._b_type = b_type
        self._upper: float | None = None
        self._lower: float | None = None
        self._trail: float | None = None
        self._pos = 0
        self._prev_hi: float | None = None
        self._prev_lo: float | None = None
        self._prev_op: float | None = None
        self._prev_cl: float | None = None
        self._prev_close: float | None = None
        self._wick_hi: deque[float] = deque(maxlen=wick_len + 4)
        self._wick_lo: deque[float] = deque(maxlen=wick_len + 4)

    def _wick_parts(self, o: float, h: float, l: float, c: float) -> tuple[float, float]:
        up = h - o if c <= o else h - c
        dn = o - l if c > o else c - l
        return up, dn

    def update(self, o: float, h: float, l: float, c: float) -> tuple[int, int]:
        prev_pos = self._pos
        if self._prev_hi is not None:
            pu, _ = self._wick_parts(self._prev_op or o, self._prev_hi, self._prev_lo or l, self._prev_cl or c)
            _, pl = self._wick_parts(self._prev_op or o, self._prev_hi, self._prev_lo or l, self._prev_cl or c)
            self._wick_hi.append(pu)
            self._wick_lo.append(pl)
        tr = h - l
        if self._prev_cl is not None:
            tr = max(tr, abs(h - self._prev_cl), abs(l - self._prev_cl))
        atr = self._atr.update(tr)
        up_wick = 0.0
        lo_wick = 0.0
        if len(self._wick_hi) >= self._wick_len:
            tail_hi = list(self._wick_hi)[-self._wick_len :]
            tail_lo = list(self._wick_lo)[-self._wick_len :]
            up_wick = sum(tail_hi) / len(tail_hi) if self._b_type == 0 else max(tail_hi)
            lo_wick = sum(tail_lo) / len(tail_lo) if self._b_type == 0 else max(tail_lo)
        if atr is None:
            self._prev_hi, self._prev_lo, self._prev_op, self._prev_cl, self._prev_close = h, l, o, c, c
            return prev_pos, self._pos
        nloss = self._mult * atr
        pu = self._upper
        pl = self._lower
        if pu is not None and self._prev_hi is not None and h < pu and self._prev_hi < pu:
            pu = min(pu, h + nloss + up_wick)
        else:
            pu = h + nloss + up_wick
        if pl is not None and self._prev_lo is not None and l > pl and self._prev_lo > pl:
            pl = max(pl, l - nloss - lo_wick)
        else:
            pl = l - nloss - lo_wick
        trail = self._trail or 0.0
        if l > trail and self._prev_lo is not None and self._prev_lo > trail:
            trail = max(trail, l - nloss - lo_wick)
        elif h < trail and self._prev_hi is not None and self._prev_hi < trail:
            trail = min(trail, h + nloss + up_wick)
        elif self._prev_cl is not None:
            if l <= trail and self._prev_cl > trail:
                trail = pu if pu is not None else trail
            elif h >= trail and self._prev_cl < trail:
                trail = pl if pl is not None else trail
        if self._prev_close is not None and self._prev_cl is not None:
            if self._prev_cl > trail and l <= trail:
                self._pos = 1
            elif self._prev_cl < trail and h >= trail:
                self._pos = -1
        self._upper, self._lower, self._trail = pu, pl, trail
        self._prev_hi, self._prev_lo, self._prev_op, self._prev_cl, self._prev_close = h, l, o, c, c
        return prev_pos, self._pos


class _Vidya:
    def __init__(self, length: int) -> None:
        self._len = length
        self._alpha = 2.0 / (length + 1.0)
        self._vud: deque[float] = deque(maxlen=9)
        self._vdd: deque[float] = deque(maxlen=9)
        self._closes: deque[float] = deque(maxlen=max(length + 4, 64))
        self.v: float | None = None
        self._prev_v: float | None = None
        self._prev_src: float | None = None

    def update(self, src: float) -> tuple[float | None, float | None, float | None]:
        self._closes.append(src)
        if self._prev_src is not None:
            if src > self._prev_src:
                self._vud.append(src - self._prev_src)
                self._vdd.append(0.0)
            elif src < self._prev_src:
                self._vdd.append(self._prev_src - src)
                self._vud.append(0.0)
            else:
                self._vud.append(0.0)
                self._vdd.append(0.0)
        self._prev_src = src
        if len(self._vud) < 9:
            return None, None, None
        vud = sum(self._vud)
        vdd = sum(self._vdd)
        denom = vud + vdd
        cmo = (vud - vdd) / denom if denom else 0.0
        if self.v is None:
            if len(self._closes) < self._len:
                return None, None, None
            sma = sum(list(self._closes)[-self._len :]) / self._len
            self.v = sma
        else:
            k = self._alpha * abs(cmo)
            self.v = k * src + (1.0 - k) * self.v
        prev, cur = self._prev_v, self.v
        self._prev_v = self.v
        return cur, prev, prev
STRATEGY_SLUG = "tv-vidya-18cbb"


class Vidya18cbbConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vidya_length: PositiveInt = 50
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.04
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Vidya18cbb(Strategy):
    def __init__(self, config: Vidya18cbbConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._vidya = _Vidya(int(config.vidya_length))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        src = (h + l + c + c) / 4.0
        cur, prev, _ = self._vidya.update(src)
        if cur is None or prev is None:
            return
        iid = self.config.instrument_id
        rising = cur > prev
        falling = cur < prev
        if rising and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        if falling and self.portfolio.is_net_long(iid):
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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
