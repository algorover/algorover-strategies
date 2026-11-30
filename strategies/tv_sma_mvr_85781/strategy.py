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


class _Jma:
    def __init__(self, length: int) -> None:
        self.length = length
        beta = 0.45 * (length - 1) / (0.45 * (length - 1) + 2)
        self.alpha = beta
        self.beta = beta
        self.tmp0 = 0.0
        self.tmp1 = 0.0
        self.tmp3 = 0.0
        self.tmp4 = 0.0
        self._warm = 0

    def update(self, src: float) -> float | None:
        self._warm += 1
        a, b = self.alpha, self.beta
        self.tmp0 = (1 - a) * src + a * self.tmp0
        self.tmp1 = (src - self.tmp0) * (1 - b) + b * self.tmp1
        tmp2 = self.tmp0 + self.tmp1
        self.tmp3 = (tmp2 - self.tmp4) * (1 - a) * (1 - a) + a * a * self.tmp3
        self.tmp4 = self.tmp4 + self.tmp3
        if self._warm < self.length:
            return None
        return self.tmp4


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5 if var > 0 else 0.0


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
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
        rs = up / dn
        return 100.0 - 100.0 / (1.0 + rs)


def cci_step(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = list(closes)[-length:]
    sma = sum(window) / length
    mad = sum(abs(x - sma) for x in window) / length
    if mad == 0:
        return 0.0
    return (window[-1] - sma) / (0.015 * mad)
STRATEGY_SLUG = "tv-sma-mvr-85781"


class SmaMvr85781Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_len: PositiveInt = 10
    slow_len: PositiveInt = 50
    use_exit_opposite: bool = True
    use_exit_close_fast: bool = False
    trade_dir: str = "Both"
    entry_mode: str = "A"
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmaMvr85781(Strategy):
    def __init__(self, config: SmaMvr85781Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._fast_src: deque[float] = deque(maxlen=128)
        self._slow_src: deque[float] = deque(maxlen=128)
        self._closes: deque[float] = deque(maxlen=128)
        self._pf: float | None = None
        self._ps: float | None = None
        self._pc: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        o, c = bar.open.as_double(), bar.close.as_double()
        self._fast_src.append(o)
        self._slow_src.append(o)
        self._closes.append(c)
        ma_f = sma_tail(self._fast_src, int(self.config.fast_len))
        ma_s = sma_tail(self._slow_src, int(self.config.slow_len))
        if ma_f is None or ma_s is None:
            return
        use_a = self.config.entry_mode.startswith("A")
        if use_a:
            long_e = self._pf is not None and self._ps is not None and self._pf <= self._ps and ma_f > ma_s
            short_e = self._pf is not None and self._ps is not None and self._pf >= self._ps and ma_f < ma_s
        else:
            long_e = self._pc is not None and self._ps is not None and self._pc <= self._ps and c > ma_s
            short_e = self._pc is not None and self._ps is not None and self._pc >= self._ps and c < ma_s
        self._pf, self._ps, self._pc = ma_f, ma_s, c
        iid = self.config.instrument_id
        can_long = self.config.trade_dir in ("Both", "Long Only")
        can_short = self.config.trade_dir in ("Both", "Short Only")
        if long_e and can_long:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if short_e and can_short:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._open(c, OrderSide.SELL)
        if self.config.use_exit_opposite and self.portfolio.is_net_long(iid) and short_e:
            self.close_all_positions(iid, reduce_only=True)
        if self.config.use_exit_opposite and self.portfolio.is_net_short(iid) and long_e:
            self.close_all_positions(iid, reduce_only=True)
        if self.config.use_exit_close_fast and self.portfolio.is_net_long(iid) and c < ma_f:
            self.close_all_positions(iid, reduce_only=True)
        if self.config.use_exit_close_fast and self.portfolio.is_net_short(iid) and c > ma_f:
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
