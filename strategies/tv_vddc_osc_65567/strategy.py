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

STRATEGY_SLUG = "tv-vddc-osc-65567"


class VddcOsc65567Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    oversold: float = -0.1
    overbought: float = 0.4
    long_sl_pct: PositiveFloat = 2.0
    long_tp_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class VddcOsc65567(Strategy):
    def __init__(self, config: VddcOsc65567Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._volumes: deque[float] = deque(maxlen=256)
        self._obv = 0.0
        self._pvt = 0.0
        self._hist: float | None = None
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c, v = bar.close.as_double(), float(bar.volume)
        pc = self._closes[-1] if self._closes else c
        ch = c - pc
        self._obv += v if ch > 0 else (-v if ch < 0 else 0.0)
        self._pvt += (ch / pc) * v if pc else 0.0
        self._closes.append(c)
        self._volumes.append(v)
        diff = self._obv - self._pvt
        prev_diff = diff if len(self._closes) < 2 else (self._obv - self._pvt)
        if len(self._closes) < 25:
            return
        nresult = ema_step(None, prev_diff, 20) or prev_diff
        hist = ema_step(self._hist, nresult - 0.0, 2)
        self._hist = hist if hist is not None else self._hist
        if self._hist is None:
            return
        iid = self.config.instrument_id
        if self._hist < float(self.config.oversold):
            if not self.portfolio.is_net_long(iid):
                self._entry = c
                self._open(c, OrderSide.BUY)
        if self._hist > float(self.config.overbought):
            if not self.portfolio.is_net_short(iid):
                self._entry = c
                self._open(c, OrderSide.SELL)
        if self._entry and self.portfolio.is_net_long(iid):
            sl = self._entry * (1 - float(self.config.long_sl_pct) / 100.0)
            tp = self._entry * (1 + float(self.config.long_tp_pct) / 100.0)
            if c <= sl or c >= tp or self._hist > float(self.config.overbought):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        if self._entry and self.portfolio.is_net_short(iid):
            sl = self._entry * (1 + float(self.config.long_sl_pct) / 100.0)
            tp = self._entry * (1 - float(self.config.long_tp_pct) / 100.0)
            if c >= sl or c <= tp or self._hist < float(self.config.oversold):
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None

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
