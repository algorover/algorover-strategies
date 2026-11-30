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

from typing import Literal


def _ratio_in(v: float, lo: float, hi: float, tol: float) -> bool:
    return v >= lo - tol and v <= hi + tol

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


def _pattern_scores(ab: float, bc: float, cd: float, xd: float, tol: float) -> list[int]:
    g = sum(
        (
            1 if _ratio_in(ab, 0.618, 0.618, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 1.13, 1.618, tol) else 0,
            1 if _ratio_in(xd, 0.786, 0.786, tol) else 0,
        )
    )
    b = sum(
        (
            1 if _ratio_in(ab, 0.382, 0.5, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 1.618, 2.618, tol) else 0,
            1 if _ratio_in(xd, 0.886, 0.886, tol) else 0,
        )
    )
    f = sum(
        (
            1 if _ratio_in(ab, 0.786, 0.786, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 1.618, 2.618, tol) else 0,
            1 if _ratio_in(xd, 1.27, 1.618, tol) else 0,
        )
    )
    c = sum(
        (
            1 if _ratio_in(ab, 0.382, 0.618, tol) else 0,
            1 if _ratio_in(bc, 0.382, 0.886, tol) else 0,
            1 if _ratio_in(cd, 2.24, 3.618, tol) else 0,
            1 if _ratio_in(xd, 1.618, 1.618, tol) else 0,
        )
    )
    return [g, b, f, c]
STRATEGY_SLUG = "tv-ema-dbl-8r3za"


class EmaDbl8r3zaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_slow: PositiveInt = 21
    ema_exit: PositiveInt = 5
    ema_conf1: PositiveInt = 1
    ema_conf2: PositiveInt = 4
    atr_len: PositiveInt = 5
    sl_atr: PositiveFloat = 1.0
    tp_atr: PositiveFloat = 6.0
    trade_type: Literal["BOTH", "LONG", "SHORT", "NONE"] = "BOTH"
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class EmaDbl8r3za(Strategy):
    def __init__(self, config: EmaDbl8r3zaConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._opens: deque[float] = deque(maxlen=50)
        self._atr = _Atr(int(config.atr_len))
        self._pos: int = 0
        self._sl_long: float | None = None
        self._sl_short: float | None = None
        self._tp_long: float | None = None
        self._tp_short: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_exit_fast: float | None = None

    def _emas(self) -> tuple[float | None, float | None, float | None, float | None, float | None]:
        opens = self._opens
        if len(opens) < int(self.config.ema_slow) + 2:
            return (None, None, None, None, None)
        def ema_on(period: int) -> float | None:
            v: float | None = None
            for x in opens:
                v = ema_step(v, x, period)
            return v
        return (
            ema_on(int(self.config.ema_fast)),
            ema_on(int(self.config.ema_slow)),
            ema_on(int(self.config.ema_exit)),
            ema_on(int(self.config.ema_conf1)),
            ema_on(int(self.config.ema_conf2)),
        )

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
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._opens.append(o)
        atr = self._atr.update(h, l, c)
        fast, slow, exit_e, c1, c2 = self._emas()
        if None in (fast, slow, exit_e, c1, c2) or atr is None:
            return
        pf, ps = self._prev_fast, self._prev_slow
        long_raw = pf is not None and ps is not None and crossed_over(pf, ps, fast, slow)
        short_raw = pf is not None and ps is not None and crossed_under(pf, ps, fast, slow)
        self._prev_fast, self._prev_slow = fast, slow
        long_c = long_raw and c1 > c2 and fast < exit_e
        short_c = short_raw and c1 < c2 and fast > exit_e
        iid = self.config.instrument_id
        tt = self.config.trade_type
        if long_c and self._pos != 1 and tt != "SHORT" and tt != "NONE":
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._pos = 1
            self._sl_long = l - float(self.config.sl_atr) * atr
            self._tp_long = h + float(self.config.tp_atr) * atr
        elif short_c and self._pos != -1 and tt != "LONG" and tt != "NONE":
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._pos = -1
            self._sl_short = h + float(self.config.sl_atr) * atr
            self._tp_short = l - float(self.config.tp_atr) * atr
        pef, pex = self._prev_exit_fast, fast
        long_exit = pef is not None and crossed_over(pef, exit_e, fast, exit_e) and self._pos == 1
        short_exit = pef is not None and crossed_over(pef, fast, exit_e, fast) and self._pos == -1
        self._prev_exit_fast = fast
        if self._pos == 1 and self._sl_long is not None and l < self._sl_long:
            self.close_all_positions(iid, reduce_only=True)
            self._pos = 0
        elif self._pos == -1 and self._sl_short is not None and h > self._sl_short:
            self.close_all_positions(iid, reduce_only=True)
            self._pos = 0
        if self._pos == 1 and self._tp_long is not None and h > self._tp_long:
            self.close_all_positions(iid, reduce_only=True)
            self._pos = 0
        elif self._pos == -1 and self._tp_short is not None and l < self._tp_short:
            self.close_all_positions(iid, reduce_only=True)
            self._pos = 0
        if long_exit and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._pos = 0
        elif short_exit and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._pos = 0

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
