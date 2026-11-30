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
    return 100.0 - (100.0 / (1.0 + rs))


def stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    h = max(list(highs)[-length:])
    lo = min(list(lows)[-length:])
    c = closes[-1]
    if h == lo:
        return 50.0
    return 100.0 * (c - lo) / (h - lo)


import math


def _linreg_vals(values: list[float], offset: int) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    sx = sy = sxx = sxy = 0.0
    for i, y in enumerate(values):
        sx += i
        sy += y
        sxx += i * i
        sxy += i * y
    den = n * sxx - sx * sx
    if den == 0:
        return values[-1]
    slope = (n * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / n
    return intercept + slope * ((n - 1) - offset)


def _stdev_vals(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))

STRATEGY_SLUG = "tv-ajay-r541-cfee2"


def _alma(vals: list[float], length: int, offset: float = 0.85, sigma: int = 5) -> float:
    if len(vals) < length:
        return vals[-1]
    window = vals[-length:]
    m = offset * (length - 1)
    s = length / sigma
    wsum = norm = 0.0
    for i, x in enumerate(window):
        w = math.exp(-((i - m) ** 2) / (2 * s * s))
        wsum += w * x
        norm += w
    return wsum / norm if norm else window[-1]


class AjayR541Cfee2Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    basis_len: PositiveInt = 2
    offset_alma: PositiveFloat = 0.85
    offset_sigma: PositiveInt = 5
    delay_offset: int = 0
    alt_multiplier: PositiveInt = 8
    use_alt: bool = True
    trade_type: str = "BOTH"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class AjayR541Cfee2(Strategy):
    def __init__(self, config: AjayR541Cfee2Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._opens: deque[float] = deque(maxlen=512)
        self._alt_close: float | None = None
        self._alt_open: float | None = None
        self._bar_i: int = 0
        self._prev_c: float | None = None
        self._prev_o: float | None = None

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
        c, o = bar.close.as_double(), bar.open.as_double()
        self._closes.append(c)
        self._opens.append(o)
        self._bar_i += 1
        if self.config.use_alt and self._bar_i % self.config.alt_multiplier != 0:
            if self._alt_close is None or self._alt_open is None:
                return
        else:
            off = self.config.delay_offset
            if len(self._closes) <= off:
                return
            cl = list(self._closes)
            op = list(self._opens)
            self._alt_close = _alma(
                cl[: len(cl) - off] if off else cl,
                self.config.basis_len,
                float(self.config.offset_alma),
                self.config.offset_sigma,
            )
            self._alt_open = _alma(
                op[: len(op) - off] if off else op,
                self.config.basis_len,
                float(self.config.offset_alma),
                self.config.offset_sigma,
            )
        pc, po = self._prev_c, self._prev_o
        ac, ao = self._alt_close, self._alt_open
        if pc is None or po is None or ac is None or ao is None:
            self._prev_c, self._prev_o = ac, ao
            return
        buy = crossed_over(pc, po, ac, ao)
        sell = crossed_under(pc, po, ac, ao)
        self._prev_c, self._prev_o = ac, ao
        tt = self.config.trade_type.upper()
        if buy and tt in ("LONG", "BOTH"):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._open(c, OrderSide.BUY)
        elif sell and tt in ("SHORT", "BOTH"):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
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
