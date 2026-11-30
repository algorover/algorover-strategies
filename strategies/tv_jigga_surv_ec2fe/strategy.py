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
from datetime import datetime, timezone


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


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
        gain, loss = max(d, 0.0), max(-d, 0.0)
        if self.avg_gain is None:
            self.avg_gain, self.avg_loss = gain, loss
            return None
        self.avg_gain = (self.avg_gain * (self.n - 1) + gain) / self.n
        self.avg_loss = (self.avg_loss * (self.n - 1) + loss) / self.n
        if self.avg_loss == 0:
            self.value = 100.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _HeikinAshi:
    def __init__(self) -> None:
        self.ha_open: float | None = None
        self.ha_close: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float]:
        ha_close = (o + h + l + c) / 4.0
        if self.ha_open is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self.ha_open + self.ha_close) / 2.0
        self.ha_open = ha_open
        self.ha_close = ha_close
        return ha_open, ha_close

STRATEGY_SLUG = "tv-jigga-surv-ec2fe"


class JiggaSurvEc2feConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    do_backtest: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class JiggaSurvEc2fe(Strategy):
    def __init__(self, config: JiggaSurvEc2feConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._vols: deque[float] = deque(maxlen=256)
        self._prev_p: float | None = None
        self._ltn: float = 0.0
        self._lclr: int = 0
        self._trade: bool = False
        self._e2: list[float] = []

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _score(self, o: float, h: float, l: float, c: float, v: float) -> float:
        cs = list(self._closes)
        if len(cs) < 30:
            return 0.0
        tri = abs(c - cs[-1]) / max(h - l, 1e-9)
        trial_inc = tri > ema_step(None, tri, 5) if len(self._e2) > 5 else False
        ema12 = sma_tail(self._closes, 12) or c
        ema29 = sma_tail(self._closes, 29) or c
        ujghd = ema12 - ema29
        wrtycv = ujghd
        kimnjg = 0.0
        d = c - cs[-1]
        mika = max(d, 0.0)
        awer = max(-d, 0.0)
        lilo = 100.0 - 100.0 / (1.0 + (mika + 1e-9) / (awer + 1e-9))
        rju = sma_tail(self._closes, 5) or c
        psju = sma_tail(self._closes, 26) or c
        circuits = 1 if rju > psju else -1
        win = list(self._closes)[-14:]
        hi, lo = max(win), min(win)
        pr = 100.0 * (c - hi) / (hi - lo + 1e-9)
        virar = 1 if pr > -42 else -1 if pr < -58 else 0
        atr = (h - l)
        mika1 = (h + l) / 2.0 - 2.0 * atr
        dn1 = (h + l) / 2.0 + 2.0 * atr
        sitar = 1 if c > dn1 else -1 if c < mika1 else 0
        trial_pts = 1 if trial_inc and c > sma_tail(self._closes, 3) else -1 if trial_inc else 0
        fitur = 1 if ujghd > 0 else -1
        mitur = 1 if kimnjg >= 0 else -1
        ritur = 1 if lilo > 58 else -1 if lilo < 42 else 0
        chikar = 1 if v > (sum(list(self._vols)[-14:]) / 14.0 if len(self._vols) >= 14 else v) else -1
        return fitur + mitur + ritur + circuits + trial_pts + virar + chikar + sitar

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if not bool(self.config.do_backtest):
            return
        iid = self.config.instrument_id
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        v = bar.volume.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._vols.append(v)
        p_raw = self._score(o, h, l, c, v)
        p_new = 0.0 if (self._prev_p is not None and self._prev_p <= 0 and p_raw >= 0) or (
            self._prev_p is not None and self._prev_p >= 0 and p_raw <= 0
        ) else p_raw
        self._prev_p = p_raw
        if self._prev_p is not None and self._prev_p < 0 and p_new >= 0:
            self._ltn = h * 1.005
            self._lclr = 1
        elif self._prev_p is not None and self._prev_p > 0 and p_new <= 0:
            self._ltn = l * 0.995
            self._lclr = -1
        entry = (h > self._ltn and self._lclr == 1) or (self._prev_p is not None and self._prev_p > 0 and p_new > 0)
        exit_ = (l < self._ltn and self._lclr == -1) or (self._prev_p is not None and self._prev_p < 0 and p_new < 0)
        if not self._trade and entry:
            self._trade = True
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        elif self._trade and exit_:
            self._trade = False
            if self.portfolio.is_net_long(iid):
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
            emit_order_sizing_rejection(self, reason=str(exc))
