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
    return 100.0 - (1.0 / (1.0 + rs))


class _TaSupertrend:
    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self.atr = _Rma(period)
        self._pc: float | None = None
        self._pu: float | None = None
        self._pl: float | None = None
        self.direction: int = 1
        self.line: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int]:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        atr = self.atr.update(tr)
        self._pc = c
        if atr is None:
            return None, self.direction
        mid = (h + l) / 2.0
        up = mid - self.factor * atr
        dn = mid + self.factor * atr
        if self._pu is not None and not (up < self._pu or c > self._pu):
            up = self._pu
        if self._pl is not None and not (dn > self._pl or c < self._pl):
            dn = self._pl
        if self.direction == 1 and c > dn:
            self.direction = -1
        elif self.direction == -1 and c < up:
            self.direction = 1
        self.line = up if self.direction < 0 else dn
        self._pu, self._pl = up, dn
        return self.line, self.direction

STRATEGY_SLUG = "tv-turtle-trader-ab643"


class TurtleTraderAb643Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    s1_long: PositiveInt = 20
    s2_long: PositiveInt = 55
    s1_exit: PositiveInt = 10
    atr_period: PositiveInt = 20
    stop_n: PositiveFloat = 1.5
    use_system2: bool = False
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TurtleTraderAb643(Strategy):
    def __init__(self, config: TurtleTraderAb643Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=128)
        self._lows: deque[float] = deque(maxlen=128)
        self._closes: deque[float] = deque(maxlen=8)
        self._trs: deque[float] = deque(maxlen=64)
        self._entry_stop: float | None = None
        self._exit_stop: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _atr(self) -> float | None:
        if len(self._trs) < self.config.atr_period:
            return None
        return sum(list(self._trs)[-self.config.atr_period :]) / self.config.atr_period

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        pc = self._closes[-1] if self._closes else None
        tr = h - l if pc is None else max(h - l, abs(h - pc), abs(l - pc))
        self._trs.append(tr)
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        win = self.config.s2_long if self.config.use_system2 else self.config.s1_long
        if len(self._highs) <= win or len(self._lows) <= self.config.s1_exit:
            return
        hi = max(list(self._highs)[-(win + 1) : -1])
        lo = min(list(self._lows)[-(win + 1) : -1])
        exit_lo = min(list(self._lows)[-(self.config.s1_exit + 1) : -1])
        exit_hi = max(list(self._highs)[-(self.config.s1_exit + 1) : -1])
        atr = self._atr()
        if atr is None:
            return
        iid = self.config.instrument_id
        long_flat = not self.portfolio.is_net_long(iid)
        short_flat = not self.portfolio.is_net_short(iid)
        if long_flat and h >= hi:
            stop = max(hi - float(self.config.stop_n) * atr, hi * 0.9)
            self._entry_stop = hi
            self._exit_stop = max(exit_lo, stop)
            self._open(c, OrderSide.BUY)
        elif short_flat and l <= lo:
            stop = min(lo + float(self.config.stop_n) * atr, lo * 1.1)
            self._entry_stop = lo
            self._exit_stop = max(exit_hi, stop)
            self._open(c, OrderSide.SELL)
        if self._exit_stop is not None:
            if self.portfolio.is_net_long(iid) and l <= self._exit_stop:
                self.close_all_positions(iid, reduce_only=True)
                self._exit_stop = None
            elif self.portfolio.is_net_short(iid) and h >= self._exit_stop:
                self.close_all_positions(iid, reduce_only=True)
                self._exit_stop = None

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
