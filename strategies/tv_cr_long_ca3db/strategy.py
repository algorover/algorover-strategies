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

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


def ema_step(prev: float | None, x: float, n: int) -> float | None:
    if prev is None:
        return x
    a = 2.0 / (n + 1.0)
    return a * x + (1.0 - a) * prev


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
        return self.v


class _Sma:
    def __init__(self, n: int) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.buf.maxlen:
            return None
        return sum(self.buf) / len(self.buf)


class _Atr:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._atr: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        tr = max(h - l, abs(h - self._prev), abs(l - self._prev))
        self._prev = c
        if self._atr is None:
            self._atr = tr
            return None
        a = 2.0 / (self.n + 1.0)
        self._atr = a * tr + (1.0 - a) * self._atr
        return self._atr


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._prev: float | None = None
        self._avg_g = self._avg_l = 0.0
        self._warm = 0
        self.v: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        g, lo = max(ch, 0.0), max(-ch, 0.0)
        if self._warm < self.n:
            self._avg_g += g
            self._avg_l += lo
            self._warm += 1
            if self._warm < self.n:
                return None
            self._avg_g /= self.n
            self._avg_l /= self.n
        else:
            self._avg_g = (self._avg_g * (self.n - 1) + g) / self.n
            self._avg_l = (self._avg_l * (self.n - 1) + lo) / self.n
        if self._avg_l == 0:
            self.v = 100.0
        else:
            rs = self._avg_g / self._avg_l
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


class _SupertrendNautilus:
    def __init__(self, mult: float, period: int) -> None:
        self._core = _Atr(period)
        self.mult = mult
        self.dir = 1
        self._up = self._dn = 0.0
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[int, int]:
        atr = self._core.update(h, l, c)
        prev = self.dir
        hl2 = (h + l) / 2.0
        if atr is None:
            self._pc = c
            return self.dir, prev
        up = hl2 - self.mult * atr
        dn = hl2 + self.mult * atr
        up = max(up, self._up) if self._pc > self._up else up
        dn = min(dn, self._dn) if self._pc < self._dn else dn
        self._up, self._dn = up, dn
        if c > self._dn:
            self.dir = -1
        elif c < self._up:
            self.dir = 1
        self._pc = c
        return self.dir, prev
STRATEGY_SLUG = "tv-cr-long-ca3db"

class CrLongCa3dbConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_len: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_len: PositiveInt = 14
    ema_len: PositiveInt = 9
    sma_len: PositiveInt = 21
    min_profit_pct: PositiveFloat = 0.1
    fib_bars: PositiveInt = 1
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class CrLongCa3db(Strategy):
    def __init__(self, config: CrLongCa3dbConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=60)
        self._highs: deque[float] = deque(maxlen=60)
        self._lows: deque[float] = deque(maxlen=60)
        self._ema9 = _Ema(int(config.ema_len))
        self._sma21 = _Sma(int(config.sma_len))
        self._rsi = _Rsi(int(config.rsi_len))
        self._pc_ema: float | None = None
        self._entry = None
        self._bars_in = 0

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
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        ema9 = self._ema9.update(c)
        sma21 = self._sma21.update(c)
        rsi = self._rsi.update(c)
        if None in (ema9, sma21, rsi) or len(self._closes) < int(self.config.bb_len):
            return
        closes = list(self._closes)
        basis = sma_tail(closes, int(self.config.bb_len)) or c
        sd = stdev_tail(closes, int(self.config.bb_len)) or 0.0
        bb_upper = basis + sd * float(self.config.bb_mult)
        bb_lower = basis - sd * float(self.config.bb_mult)
        fib_n = max(3, int(self.config.fib_bars))
        swing_hi = max(list(self._highs)[-fib_n:])
        swing_lo = min(list(self._lows)[-fib_n:])
        valid = swing_hi > swing_lo
        fib38 = swing_lo + (swing_hi - swing_lo) * 0.382 if valid else None
        fib62 = swing_lo + (swing_hi - swing_lo) * 0.618 if valid else None
        if fib38 is None or fib62 is None:
            return
        fib_lo, fib_hi = min(fib38, fib62), max(fib38, fib62)
        in_fib = fib_lo <= c <= fib_hi
        trend_down = c < sma21 and sma21 < (self._sma21.buf[-2] if len(self._sma21.buf) >= 2 else sma21)
        ema_turn_up = self._pc_ema is not None and ema9 > self._pc_ema and self._ema9.v is not None
        lows = list(self._lows)
        valley = (
            trend_down
            and in_fib
            and ema9 > self._pc_ema
            and len(lows) >= 3
            and lows[-2] < lows[-3]
            and lows[-2] < l
        )
        buy_up = (
            not trend_down
            and c < bb_lower
            and rsi < 20.0
            and ema_turn_up
            and in_fib
        )
        enter = (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)) and (buy_up or valley)
        delta = (ema9 - sma21) / sma21 if sma21 else 0.0
        sell_sig = (
            self.portfolio.is_net_long(iid)
            and c > bb_upper
            and rsi > 81.0
            and ema9 > sma21
            and delta <= 0.01
        )
        if self.portfolio.is_net_long(iid):
            self._bars_in += 1
            ep = self._entry or c
            have_profit = c >= ep * (1.0 + float(self.config.min_profit_pct) / 100.0)
            time_exit = self._bars_in >= int(self.config.fib_bars) and have_profit
            if sell_sig and have_profit:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._bars_in = 0
            elif time_exit:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._bars_in = 0
        if enter:
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._bars_in = 0
        self._pc_ema = ema9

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
