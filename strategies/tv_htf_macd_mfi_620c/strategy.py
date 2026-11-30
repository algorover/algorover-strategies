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
        self._tr: deque[float] = deque(maxlen=n)
        self.v: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        self._tr.append(tr)
        if len(self._tr) < self.n:
            return None
        if self.v is None:
            self.v = sum(self._tr) / self.n
        else:
            self.v = (self.v * (self.n - 1) + tr) / self.n
        return self.v

STRATEGY_SLUG = "tv-htf-macd-mfi-620c"


class HtfMacdMfi620cConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 19
    fast_length: PositiveInt = 7
    slow_length: PositiveInt = 23
    signal_length: PositiveInt = 10
    mfi_length: PositiveInt = 15
    mfi_lower: PositiveFloat = 12.0
    atr_period: PositiveInt = 40
    sl_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HtfMacdMfi620c(Strategy):
    def __init__(self, config: HtfMacdMfi620cConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=800)
        self._hlc: deque[float] = deque(maxlen=800)
        self._vols: deque[float] = deque(maxlen=800)
        self._macd = None
        self._signal = None
        self._pmacd = None
        self._psig = None
        self._pmf = None
        self._entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _ema_list(self, values: list[float], length: int) -> float | None:
        ema = None
        for v in values:
            ema = ema_step(ema, v, length)
        return ema

    def _mfi(self, length: int) -> float | None:
        if len(self._hlc) < length + 1:
            return None
        up = down = 0.0
        hlc = list(self._hlc)
        vols = list(self._vols)
        for i in range(-length, 0):
            src = hlc[i]
            prev = hlc[i - 1]
            vol = vols[i]
            if src > prev:
                up += vol * src
            elif src < prev:
                down += vol * src
        if down == 0:
            return 100.0
        if up == 0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + up / down))

    def _atr(self, n: int) -> float | None:
        if len(self._closes) < n + 1:
            return None
        trs = []
        cl = list(self._closes)
        for i in range(-n, 0):
            h = cl[i]
            l = cl[i] * 0.999
            pc = cl[i - 1]
            trs.append(max(h - l, abs(h - pc), abs(l - pc)))
        return sum(trs) / len(trs)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        c = bar.close.as_double()
        h, l, v = bar.high.as_double(), bar.low.as_double(), bar.volume.as_double()
        hlc3 = (h + l + c) / 3.0
        self._closes.append(c)
        self._hlc.append(hlc3)
        self._vols.append(v)
        closes = list(self._closes)
        if len(closes) < self.config.slow_length + self.config.signal_length:
            return
        lead1 = self._ema_list(closes, self.config.ribbon_period)
        lead2 = sma_tail(self._closes, self.config.ribbon_period)
        if lead1 is None or lead2 is None:
            return
        ut = lead2 < lead1
        fast = self._ema_list(closes, self.config.fast_length)
        slow = self._ema_list(closes, self.config.slow_length)
        if fast is None or slow is None:
            return
        macd = fast - slow
        signal = ema_step(self._signal, macd, self.config.signal_length)
        mf = self._mfi(self.config.mfi_length)
        if signal is None or mf is None:
            self._macd, self._signal = macd, signal
            return
        x_macd = crossed_over(self._pmacd or macd, self._psig or signal, macd, signal)
        x_mfi = crossed_over(self._pmf or mf, self.config.mfi_lower, mf, self.config.mfi_lower)
        entry = ut and (x_macd or (x_mfi and lead2 < lead1))
        iid = self.config.instrument_id
        if entry and (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._entry = c
            self._open(c, OrderSide.BUY)
        if self._entry is not None and self.portfolio.is_net_long(iid):
            atr = self._atr(self.config.atr_period)
            if atr is not None:
                sl = self._entry - self.config.sl_mult * atr
                if c < sl:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
        self._pmacd, self._psig, self._pmf = macd, signal, mf
        self._macd, self._signal = macd, signal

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
