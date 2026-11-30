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


def wma_list(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / den


def hma_list(values: list[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    w_half = wma_list(values, half)
    w_full = wma_list(values, length)
    if w_half is None or w_full is None:
        return None
    return wma_list([2.0 * w_half - w_full], sqrt_l)


def tema_list(values: list[float], period: int) -> float | None:
    if len(values) < period + 2:
        return None
    e1 = e2 = e3 = None
    for v in values:
        e1 = ema_step(e1, v, period)
        if e1 is None:
            continue
        e2 = ema_step(e2, e1, period)
        if e2 is None:
            continue
        e3 = ema_step(e3, e2, period)
    if e1 is None or e2 is None or e3 is None:
        return None
    return 3.0 * e1 - 3.0 * e2 + e3


def vwma_list(closes: list[float], volumes: list[float], length: int) -> float | None:
    if len(closes) < length or len(volumes) < length:
        return None
    cwin = closes[-length:]
    vwin = volumes[-length:]
    denom = sum(vwin)
    if denom == 0:
        return None
    return sum(c * v for c, v in zip(cwin, vwin)) / denom


def ma_variant(
    closes: list[float], volumes: list[float], length: int, ma_type: str
) -> float | None:
    if ma_type == "SMA":
        if len(closes) < length:
            return None
        return sum(closes[-length:]) / length
    if ma_type == "EMA":
        v = None
        for c in closes:
            v = ema_step(v, c, length)
        return v
    if ma_type == "VWMA":
        return vwma_list(closes, volumes, length)
    if ma_type == "HMA":
        return hma_list(closes, length)
    if ma_type == "TEMA":
        return tema_list(closes, length)
    return hma_list(closes, length)


def roc_pct(series: list[float], length: int) -> float | None:
    if len(series) <= length:
        return None
    cur, prev = series[-1], series[-(length + 1)]
    if prev == 0:
        return None
    return 100.0 * (cur - prev) / prev


class _HeikinAshi:
    def __init__(self) -> None:
        self.ha_open: float | None = None
        self.ha_close: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        ha_close = (o + h + l + c) / 4.0
        if self.ha_open is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self.ha_open + self.ha_close) / 2.0
        ha_high = max(h, ha_open, ha_close)
        ha_low = min(l, ha_open, ha_close)
        self.ha_open = ha_open
        self.ha_close = ha_close
        return ha_open, ha_high, ha_low, ha_close


class _DmiAdx:
    def __init__(self, length: int) -> None:
        self._tr = _Rma(length)
        self._pdm = _Rma(length)
        self._mdm = _Rma(length)
        self._dx = _Rma(length)
        self._ph = self._pl = self._pc = None
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        down = self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        tr_r = self._tr.update(tr)
        p_r = self._pdm.update(p_dm)
        m_r = self._mdm.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (tr_r, p_r, m_r) or tr_r == 0 or (p_r + m_r) == 0:
            return None
        dx = 100.0 * abs(p_r - m_r) / (p_r + m_r)
        adx = self._dx.update(dx)
        self.adx = adx
        return adx


def donchian_mid(lows: list[float], highs: list[float], length: int) -> float | None:
    if len(lows) < length or len(highs) < length:
        return None
    return (min(lows[-length:]) + max(highs[-length:])) / 2.0


def hull_lagged(values: list[float], q: int) -> float | None:
    if len(values) < q + 2:
        return None
    half = max(1, round(q / 2))
    sqn = max(1, round(math.sqrt(q)))
    wh = wma_list(values, half)
    wf = wma_list(values, q)
    if wh is None or wf is None:
        return None
    return wma_list([2.0 * wh - wf], sqn)
STRATEGY_SLUG = "tv-mr-inc-f94f9"


class MrIncF94f9Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 30
    initial_percent: PositiveFloat = 5.0
    percent_step: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class MrIncF94f9(Strategy):
    def __init__(self, config: MrIncF94f9Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._last_buy: float | None = None
        self._last_sell: float | None = None

    @staticmethod
    def _pct_diff(a: float, b: float) -> float:
        if b == 0:
            return 0.0
        return abs(a - b) / b * 100.0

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
        c = bar.close.as_double()
        lo = bar.low.as_double()
        hi = bar.high.as_double()
        self._closes.append(c)
        if len(self._closes) < int(self.config.ma_length):
            return
        ma = sum(list(self._closes)[-int(self.config.ma_length) :]) / int(self.config.ma_length)
        init_pct = float(self.config.initial_percent)
        step = float(self.config.percent_step)
        if lo < ma:
            if self._last_buy is None:
                if self._pct_diff(lo, ma) >= init_pct:
                    if self.portfolio.is_net_short(iid):
                        self.close_all_positions(iid, reduce_only=True)
                    self._open(c, OrderSide.BUY)
                    self._last_buy = lo
            elif lo < self._last_buy and self._pct_diff(lo, self._last_buy) >= step:
                if not self.portfolio.is_net_long(iid):
                    self._open(c, OrderSide.BUY)
                else:
                    self._open(c, OrderSide.BUY)
                self._last_buy = lo
        if hi > ma:
            if self._last_sell is None:
                if self._pct_diff(hi, ma) >= init_pct:
                    if self.portfolio.is_net_long(iid):
                        self.close_all_positions(iid, reduce_only=True)
                    self._open(c, OrderSide.SELL)
                    self._last_sell = hi
            elif hi > self._last_sell and self._pct_diff(hi, self._last_sell) >= step:
                if not self.portfolio.is_net_short(iid):
                    self._open(c, OrderSide.SELL)
                else:
                    self._open(c, OrderSide.SELL)
                self._last_sell = hi
        if c >= ma and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._last_buy = None
        if c <= ma and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
            self._last_sell = None
        if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
            self._last_buy = None
            self._last_sell = None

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
