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


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_tail(values, half)
    w_full = wma_tail(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_tail([2.0 * w_half - w_full], sqrt_l)


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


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
        self._pc: float | None = None

    def update_tr(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        if self.v is None:
            self.v = tr
            return None
        self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
        return self.v


def tema_value(values: list[float], period: int) -> float | None:
    if len(values) < period + 2:
        return None
    e1 = e2 = e3 = None
    for v in values:
        e1 = ema_step(e1, v, period)
        if e1 is None:
            continue
        e2 = ema_step(e2, e1, period)
        if e2 is None:
            continue
        e3 = ema_step(e3, e2, period)
    if e1 is None or e2 is None or e3 is None:
        return None
    return 3.0 * e1 - 3.0 * e2 + e3


def roc_pct(series: list[float], length: int) -> float | None:
    if len(series) <= length:
        return None
    prev = series[-length - 1]
    if prev == 0:
        return None
    return (series[-1] - prev) / prev


class _LucidSar:
    def __init__(self, af_initial: float, af_increment: float, af_maximum: float) -> None:
        self._af_initial = af_initial
        self._af_increment = af_increment
        self._af_maximum = af_maximum
        self.uptrend = True
        self.newtrend = False
        self._prev_uptrend = True
        self._prev_newtrend = False
        self._prev_ep = 0.0
        self._prev_sar = 0.0
        self._prev_af = af_initial
        self._low_m1 = 0.0
        self._low_m2 = 0.0
        self._high_m1 = 0.0
        self._high_m2 = 0.0
        self._bar_index = -1
        self.ready = False

    def on_bar(self, high: float, low: float) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            self._prev_ep = high
            self._prev_sar = low
            self._low_m1 = low
            self._high_m1 = high
            return
        self.ready = True
        prev_uptrend = self._prev_uptrend
        prev_newtrend = self._prev_newtrend
        prev_ep = self._prev_ep
        prev_sar = self._prev_sar
        prev_af = self._prev_af
        if prev_uptrend:
            ep = max(high, prev_ep)
        else:
            ep = min(low, prev_ep)
        if prev_newtrend:
            af = self._af_initial
        elif ep != prev_ep:
            af = min(self._af_maximum, prev_af + self._af_increment)
        else:
            af = prev_af
        sar = prev_sar + af * (ep - prev_sar)
        uptrend = prev_uptrend
        newtrend = False
        if prev_uptrend:
            if prev_newtrend:
                sar = max(high, prev_ep)
                ep = min(low, self._low_m1)
            else:
                sar = min(sar, self._low_m1)
                if self._bar_index > 1:
                    sar = min(sar, self._low_m2)
                if sar > low:
                    uptrend = False
                    newtrend = True
                    sar = max(high, prev_ep)
                    ep = min(low, self._low_m1)
                else:
                    uptrend = True
        elif prev_newtrend:
            sar = min(low, prev_ep)
            ep = max(high, self._high_m1)
        else:
            sar = max(sar, self._high_m1)
            if self._bar_index > 1:
                sar = max(sar, self._high_m2)
            if sar < high:
                uptrend = True
                newtrend = True
                sar = min(low, prev_ep)
                ep = max(high, self._high_m1)
            else:
                uptrend = False
        self.uptrend = uptrend
        self.newtrend = newtrend
        self._prev_uptrend = uptrend
        self._prev_newtrend = newtrend
        self._prev_ep = ep
        self._prev_sar = sar
        self._prev_af = af
        self._low_m2 = self._low_m1
        self._high_m2 = self._high_m1
        self._low_m1 = low
        self._high_m1 = high
STRATEGY_SLUG = "tv-adx-bb-ao-f677f"


class AdxBbAoF677fConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bb_overbought: PositiveFloat = 0.75
    bb_oversold: PositiveFloat = 0.25
    ao_floor: PositiveFloat = 2.0
    adx_floor: PositiveFloat = 15.0
    take_profit_pct: PositiveFloat = 0.10
    stop_loss_pct: PositiveFloat = 0.05
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class AdxBbAoF677f(Strategy):
    def __init__(self, config: AdxBbAoF677fConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._ema5 = _Ema(5)
        self._ema21 = _Ema(21)
        self._ema50 = _Ema(50)
        self._ema200 = _Ema(200)
        self._tr = _Rma(14)
        self._pdm = _Rma(14)
        self._mdm = _Rma(14)
        self._adx = _Rma(14)

    def _adx_val(self, h: float, l: float, c: float) -> float | None:
        if len(self._closes) < 2:
            return None
        up = h - list(self._highs)[-2]
        down = list(self._lows)[-2] - l
        plus = up if up > down and up > 0 else 0.0
        minus = down if down > up and down > 0 else 0.0
        tr = self._tr.update_tr(h, l, c)
        pdi = self._pdm.update(plus)
        mdi = self._mdm.update(minus)
        if tr is None or pdi is None or mdi is None or tr == 0:
            return None
        p = 100.0 * pdi / tr
        m = 100.0 * mdi / tr
        s = p + m
        if s == 0:
            return None
        return self._adx.update(100.0 * abs(p - m) / s)

    def _bracket(self, iid: InstrumentId, h: float, l: float, long_side: bool) -> None:
        pos = self.cache.positions_open(instrument_id=iid, strategy_id=self.id)
        if not pos:
            return
        entry = float(pos[0].avg_px_open)
        if long_side:
            if l <= entry * (1.0 - float(self.config.stop_loss_pct)) or h >= entry * (
                1.0 + float(self.config.take_profit_pct)
            ):
                self.close_all_positions(iid, reduce_only=True)
        elif h >= entry * (1.0 + float(self.config.stop_loss_pct)) or l <= entry * (
            1.0 - float(self.config.take_profit_pct)
        ):
            self.close_all_positions(iid, reduce_only=True)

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
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        hl2 = (h + l) / 2.0
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        closes = list(self._closes)
        e5, e21 = self._ema5.update(c), self._ema21.update(c)
        e50, e200 = self._ema50.update(c), self._ema200.update(c)
        basis = sma_tail(self._closes, int(self.config.bb_len))
        dev = stdev_tail(closes, int(self.config.bb_len))
        if None in (e5, e21, e50, e200, basis, dev):
            return
        upper, lower = basis + float(self.config.bb_mult) * dev, basis - float(self.config.bb_mult) * dev
        bbr = (c - lower) / (upper - lower) if upper != lower else 0.5
        ao_fast = sma_tail(self._closes, 5)
        ao_slow = sma_tail(self._closes, 34)
        if ao_fast is None or ao_slow is None:
            return
        ao = ao_fast - ao_slow
        adx = self._adx_val(h, l, c)
        if adx is None:
            return
        long_sig = (
            e5 > e21
            and e50 > e200
            and bbr > float(self.config.bb_overbought)
            and ao > float(self.config.ao_floor)
            and adx > float(self.config.adx_floor)
        )
        short_sig = (
            e5 < e21
            and e50 < e200
            and bbr < float(self.config.bb_oversold)
            and ao < -float(self.config.ao_floor)
            and adx > float(self.config.adx_floor)
        )
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        elif short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid):
            self._bracket(iid, h, l, True)
        elif self.portfolio.is_net_short(iid):
            self._bracket(iid, h, l, False)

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
