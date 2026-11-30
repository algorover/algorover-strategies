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


def wma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    weights = list(range(1, length + 1))
    return sum(w * x for w, x in zip(weights, window)) / sum(weights)


def hma_tail(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_n = max(1, int(round(length**0.5)))
    w1 = wma_tail(values, half)
    w2 = wma_tail(values, length)
    if w1 is None or w2 is None:
        return None
    raw = 2.0 * w1 - w2
    return wma_tail(deque([raw], maxlen=sqrt_n + length), sqrt_n) if False else raw
    # store diff series in strategy — helper returns intermediate only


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


class _AtrRma:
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


def stdev_pop_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


def _donchian(hs: deque[float], ls: deque[float], n: int) -> float:
    hh = max(list(hs)[-n:])
    ll = min(list(ls)[-n:])
    return (hh + ll) / 2.0


def _bcwsma_step(prev: float | None, src: float, length: int, m: int = 1) -> float:
    if prev is None:
        return src
    return (m * src + (length - m) * prev) / length
STRATEGY_SLUG = "tv-ichi-swing-1ace3"


class IchiSwing1ace3Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    uptrend_len: PositiveInt = 4
    downtrend_len: PositiveInt = 4
    conv: PositiveInt = 9
    base: PositiveInt = 26
    span_b: PositiveInt = 52
    disp: PositiveInt = 26
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class IchiSwing1ace3(Strategy):
    def __init__(self, config: IchiSwing1ace3Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._hs: deque[float] = deque(maxlen=200)
        self._ls: deque[float] = deque(maxlen=200)
        self._cs: deque[float] = deque(maxlen=200)
        self._conv: deque[float] = deque(maxlen=80)
        self._base: deque[float] = deque(maxlen=80)
        self._pk = self._pd = None
        self._pj_hist: deque[float] = deque(maxlen=5)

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
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        if len(self._cs) < 12:
            return
        hh = max(list(self._hs)[-9:])
        ll = min(list(self._ls)[-9:])
        rsv = 100.0 * (c - ll) / (hh - ll) if hh != ll else 50.0
        self._pk = _bcwsma_step(self._pk, rsv, 3, 1)
        self._pd = _bcwsma_step(self._pd, self._pk, 3, 1)
        pj = 3 * self._pk - 2 * self._pd if self._pk is not None and self._pd is not None else None
        if pj is None:
            return
        self._pj_hist.append(pj)
        avgh = sma_tail(self._hs, int(self.config.uptrend_len))
        avgl = sma_tail(self._ls, int(self.config.downtrend_len))
        if avgh is None or avgl is None:
            return
        uptrend = h > avgh
        downtrend = l < avgl
        conv = _donchian(self._hs, self._ls, int(self.config.conv))
        base = _donchian(self._hs, self._ls, int(self.config.base))
        self._conv.append(conv)
        self._base.append(base)
        if len(self._conv) < 2:
            return
        tk_bull = crossed_over(list(self._conv)[-2], list(self._base)[-2], conv, base)
        tk_bear = crossed_under(list(self._conv)[-2], list(self._base)[-2], conv, base)
        rising_pj = len(self._pj_hist) >= 3 and list(self._pj_hist)[-2] > list(self._pj_hist)[-3]
        falling_pj = len(self._pj_hist) >= 3 and list(self._pj_hist)[-2] < list(self._pj_hist)[-3]
        buy = (tk_bull or tk_bear) and rising_pj and uptrend
        sell = (tk_bull or tk_bear) and falling_pj and downtrend
        if buy and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        if sell and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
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
            emit_order_sizing_rejection(self, reason=str(exc))
