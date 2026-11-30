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

STRATEGY_SLUG = "tv-glow-ribbon-2ec01"


class GlowRibbon2ec01Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    base_len: PositiveInt = 21
    atr_len: PositiveInt = 10
    band_mult: PositiveFloat = 2.0
    pull_on: bool = True
    tp_on: bool = True
    tp_r: PositiveFloat = 2.0
    longs_on: bool = True
    shorts_on: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class GlowRibbon2ec01(Strategy):
    def __init__(self, config: GlowRibbon2ec01Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=300)
        self._highs: deque[float] = deque(maxlen=5)
        self._lows: deque[float] = deque(maxlen=5)
        self._basis: float | None = None
        self._atr = _Atr(int(config.atr_len))
        self._lo: float | None = None
        self._hi: float | None = None
        self._dir = 0
        self._prev_dir = 0
        self._entry_dist: float | None = None
        self._entry: float | None = None
        self._stop_price: float | None = None
        self._target: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        prev_c = self._closes[-1] if self._closes else None
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._basis = ema_step(self._basis, c, int(self.config.base_len))
        atr = self._atr.update(h, l, c)
        if self._basis is None or atr is None or prev_c is None:
            return
        lo_new = self._basis - float(self.config.band_mult) * atr
        hi_new = self._basis + float(self.config.band_mult) * atr
        p_lo = self._lo
        p_hi = self._hi
        if p_lo is None:
            self._lo, self._hi = lo_new, hi_new
        else:
            self._lo = lo_new if lo_new > p_lo or prev_c < p_lo else p_lo
            self._hi = hi_new if hi_new < p_hi or prev_c > p_hi else p_hi
        if self._dir == 0:
            self._dir = 1 if c > self._basis else -1
        elif self._dir == 1 and c < (p_lo if p_lo is not None else self._lo):
            self._dir = -1
        elif self._dir == -1 and c > (p_hi if p_hi is not None else self._hi):
            self._dir = 1
        prev_dir = self._prev_dir
        stop_line = self._lo if self._dir == 1 else self._hi
        flip_bull = self._dir == 1 and prev_dir != 1
        flip_bear = self._dir == -1 and prev_dir != -1
        pull_bull = (
            self.config.pull_on
            and self._dir == 1
            and prev_dir == 1
            and c > self._basis
            and prev_c <= self._basis
            and (not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(self.config.instrument_id))
        )
        pull_bear = (
            self.config.pull_on
            and self._dir == -1
            and prev_dir == -1
            and c < self._basis
            and prev_c >= self._basis
            and (not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(self.config.instrument_id))
        )
        self._prev_dir = self._dir
        iid = self.config.instrument_id
        dist = abs(c - stop_line) if stop_line is not None else 0.0
        if self._entry is not None and self._stop_price is not None:
            ref = self._entry
            tgt = self._target
            if self.portfolio.is_net_long(iid) and (l <= self._stop_price or (tgt is not None and h >= tgt)):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._target = self._entry_dist = None
            elif self.portfolio.is_net_short(iid) and (h >= self._stop_price or (tgt is not None and l <= tgt)):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = self._target = self._entry_dist = None
        if stop_line is None or dist <= 0:
            return
        enter_long = (flip_bull and self.config.longs_on) or pull_bull
        enter_short = (flip_bear and self.config.shorts_on) or pull_bear
        if enter_long:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._entry = c
                self._entry_dist = dist
                self._stop_price = self._lo
                self._target = c + float(self.config.tp_r) * dist if self.config.tp_on else None
                self._open(c, OrderSide.BUY)
        elif enter_short:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._entry = c
                self._entry_dist = dist
                self._stop_price = self._hi
                self._target = c - float(self.config.tp_r) * dist if self.config.tp_on else None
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
