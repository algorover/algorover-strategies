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


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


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


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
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


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    return math.sqrt(sum((x - m) ** 2 for x in window) / length)


class _Supertrend:
    def __init__(self, atr_len: int, mult: float) -> None:
        self._atr = _Atr(atr_len)
        self.mult = mult
        self.value: float = 0.0
        self.dir: int = 1
        self._up: float = 0.0
        self._dn: float = 0.0
        self._prev_up = 0.0
        self._prev_dn = 0.0

    def update(self, h: float, l: float, c: float) -> tuple[float, int]:
        atr = self._atr.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None:
            self.value = hl2
            return self.value, self.dir
        up = hl2 - self.mult * atr
        dn = hl2 + self.mult * atr
        up1 = self._up
        dn1 = self._dn
        self._up = up if (up1 == 0.0 or c > up1) else min(up, up1)
        self._dn = dn if (dn1 == 0.0 or c < dn1) else max(dn, dn1)
        prev = self.dir
        if prev == -1 and c < self._up:
            self.dir = 1
        elif prev == 1 and c > self._dn:
            self.dir = -1
        self.value = self._dn if self.dir == 1 else self._up
        return self.value, self.dir

STRATEGY_SLUG = "tv-donch-br-d45da"


class DonchBrD45daConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_len: PositiveInt = 20
    exit_len: PositiveInt = 10
    atr_len: PositiveInt = 14
    atr_mult: PositiveFloat = 1.5
    ema_len: PositiveInt = 50
    use_vol_filter: bool = True
    use_volume_filter: bool = False
    vol_sma_len: PositiveInt = 20
    warmup_days: PositiveInt = 80
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 0.36
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class DonchBrD45da(Strategy):
    def __init__(self, config: DonchBrD45daConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=int(config.entry_len) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.entry_len) + 5)
        self._vols: deque[float] = deque(maxlen=int(config.vol_sma_len) + 5)
        self._atrs: deque[float] = deque(maxlen=25)
        self._atr = _Atr(int(config.atr_len))
        self._ema = _Ema(int(config.ema_len))
        self._rsi = _Rsi(14)
        self._stop_price: float | None = None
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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = bar.volume.as_double()
        self._highs.append(h)
        self._lows.append(l)
        self._vols.append(v)
        atr = self._atr.update(h, l, c)
        if atr is not None:
            self._atrs.append(atr)
        ema = self._ema.update(c)
        rsi = self._rsi.update(c)
        el, xl = int(self.config.entry_len), int(self.config.exit_len)
        if len(self._highs) <= el or ema is None or rsi is None or atr is None:
            return
        phh = max(list(self._highs)[-el - 1:-1])
        pll = min(list(self._lows)[-el - 1:-1])
        pel = min(list(self._lows)[-xl - 1:-1])
        pes = max(list(self._highs)[-xl - 1:-1])
        vol_ok = True
        if self.config.use_vol_filter and len(self._atrs) >= 20:
            vol_ok = atr > sum(self._atrs) / len(self._atrs)
        vs = int(self.config.vol_sma_len)
        vol_pass = (not self.config.use_volume_filter) or (
            len(self._vols) >= vs and v > sum(list(self._vols)[-vs:]) / vs
        )
        iid = self.config.instrument_id
        if c > phh and c > ema and rsi > 50 and vol_ok and vol_pass and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.BUY)
            self._stop_price = c - atr * float(self.config.atr_mult)
        if c < pll and c < ema and rsi < 50 and vol_ok and vol_pass and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._open(c, OrderSide.SELL)
            self._stop_price = c + atr * float(self.config.atr_mult)
        if self.portfolio.is_net_long(iid):
            if (self._stop_price and l <= self._stop_price) or c < pel:
                self.close_all_positions(self.config.instrument_id)
                self._stop_price = None
        if self.portfolio.is_net_short(iid):
            if (self._stop_price and h >= self._stop_price) or c > pes:
                self.close_all_positions(self.config.instrument_id)
                self._stop_price = None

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
