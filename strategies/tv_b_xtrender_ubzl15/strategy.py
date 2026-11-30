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

STRATEGY_SLUG = "tv-b-xtrender-ubzl15"


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        alpha = 2.0 / (self.n + 1.0)
        if self.v is None:
            self.v = x
            return None
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


def _rsi_from_series(vals: deque[float], length: int) -> float | None:
    if len(vals) < length + 1:
        return None
    gains = losses = 0.0
    window = list(vals)[-length - 1 :]
    for i in range(1, len(window)):
        d = window[i] - window[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = gains / losses
    return 100.0 - 100.0 / (1.0 + rs)


class BXtrenderUbzl15Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_l1: PositiveInt = 5
    short_l2: PositiveInt = 20
    short_l3: PositiveInt = 15
    long_l1: PositiveInt = 20
    long_l2: PositiveInt = 15
    ma_use: bool = True
    ma_len: PositiveInt = 200
    tsl_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BXtrenderUbzl15(Strategy):
    def __init__(self, config: BXtrenderUbzl15Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._e5 = _Ema(int(config.short_l1))
        self._e20 = _Ema(int(config.short_l2))
        self._e20b = _Ema(int(config.long_l1))
        self._ma = _Ema(int(config.ma_len))
        self._short_src: deque[float] = deque(maxlen=int(config.short_l3) + 4)
        self._long_src: deque[float] = deque(maxlen=int(config.long_l2) + 4)
        self._long_stop: float = 0.0
        self._short_stop: float = 0.0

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
        c = bar.close.as_double()
        e5 = self._e5.update(c)
        e20 = self._e20.update(c)
        e20b = self._e20b.update(c)
        ma = self._ma.update(c)
        if e5 is None or e20 is None or e20b is None:
            return
        self._short_src.append(e5 - e20)
        self._long_src.append(e20b)
        st = _rsi_from_series(self._short_src, int(self.config.short_l3))
        lt = _rsi_from_series(self._long_src, int(self.config.long_l2))
        if st is None or lt is None:
            return
        st_o = st - 50.0
        lt_o = lt - 50.0
        ma_long = (not self.config.ma_use) or (ma is not None and c > ma)
        ma_short = (not self.config.ma_use) or (ma is not None and c < ma)
        long_sig = st_o > 0 and lt_o > 0 and ma_long
        short_sig = st_o < 0 and lt_o < 0 and ma_short
        close_long = st_o < 0 or lt_o < 0
        close_short = st_o > 0 or lt_o > 0
        iid = self.config.instrument_id
        sl_val = c * float(self.config.tsl_pct) / 100.0
        if long_sig and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._long_stop = max(c - sl_val, self._long_stop)
        elif close_long and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._long_stop = 0.0
        if short_sig and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._short_stop = min(c + sl_val, self._short_stop or c + sl_val)
        elif close_short and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._short_stop = 0.0
        if self.portfolio.is_net_long(iid) and self._long_stop > 0 and c <= self._long_stop:
            self.close_all_positions(iid, reduce_only=True)
            self._long_stop = 0.0
        elif self.portfolio.is_net_short(iid) and self._short_stop > 0 and c >= self._short_stop:
            self.close_all_positions(iid, reduce_only=True)
            self._short_stop = 0.0
        if self.portfolio.is_net_long(iid):
            self._long_stop = max(c - sl_val, self._long_stop)
        elif self.portfolio.is_net_short(iid):
            self._short_stop = min(c + sl_val, self._short_stop) if self._short_stop else c + sl_val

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
