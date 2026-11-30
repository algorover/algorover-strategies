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


def stdev_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    m = sum(window) / length
    var = sum((x - m) ** 2 for x in window) / length
    return math.sqrt(var)


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denom = length * (length + 1) / 2.0
    return sum(v * (i + 1) for i, v in enumerate(window)) / denom


def hma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    half = max(1, length // 2)
    sqrt_l = max(1, int(math.sqrt(length)))
    wh = wma_tail(values, half)
    wf = wma_tail(values, length)
    if wh is None or wf is None:
        return None
    return wma_tail([2.0 * wh - wf], sqrt_l)


class _VwapSession:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def step(self, day_key: str, tp: float, vol: float) -> float | None:
        if day_key != self._day:
            self._day = day_key
            self._pv = self._vol = 0.0
        if vol <= 0:
            return self.value
        self._pv += tp * vol
        self._vol += vol
        self.value = self._pv / self._vol
        return self.value


class _WeekVwap:
    def __init__(self) -> None:
        self._wk: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None
        self.prev: float | None = None

    def step(self, week_key: str, tp: float, vol: float) -> float | None:
        if week_key != self._wk:
            self._wk = week_key
            self._pv = self._vol = 0.0
        if vol > 0:
            self._pv += tp * vol
            self._vol += vol
            if self._vol > 0:
                self.prev = self.value
                self.value = self._pv / self._vol
        return self.value


class _EmaSeed:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        self.v = ema_step(self.v, x, self.length)
        return self.v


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


class _VolStop:
    def __init__(self, atr_len: int, factor: float) -> None:
        self.atr = _AtrRma(atr_len)
        self.factor = factor
        self.max_v = 0.0
        self.min_v = 0.0
        self.uptrend = True
        self.stop = 0.0
        self._seeded = False

    def update(self, src: float, h: float, l: float) -> tuple[float | None, bool]:
        atr = self.atr.update(h, l, src)
        if atr is None:
            return None, self.uptrend
        atr_m = atr * self.factor
        if not self._seeded:
            self.max_v = self.min_v = src
            self.stop = src
            self._seeded = True
            return self.stop, self.uptrend
        prev_uptrend = self.uptrend
        self.max_v = max(self.max_v, src)
        self.min_v = min(self.min_v, src)
        if self.uptrend:
            self.stop = max(self.stop, self.max_v - atr_m)
        else:
            self.stop = min(self.stop, self.min_v + atr_m)
        self.uptrend = src - self.stop >= 0.0
        if self.uptrend != prev_uptrend:
            self.max_v = self.min_v = src
            self.stop = self.max_v - atr_m if self.uptrend else self.min_v + atr_m
        return self.stop, self.uptrend


class _HeikinAshi:
    def __init__(self) -> None:
        self.ha_open: float | None = None
        self.ha_close: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> float:
        ha_close = (o + h + l + c) / 4.0
        if self.ha_open is None:
            ha_open = (o + c) / 2.0
        else:
            ha_open = (self.ha_open + self.ha_close) / 2.0
        self.ha_open = ha_open
        self.ha_close = ha_close
        return ha_close


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 0
        self._init = False

    def update(self, h: float, l: float) -> float | None:
        if not self._init:
            self.trend = 1
            self.psar = l
            self.ep = h
            self._init = True
            return self.psar
        prev = self.psar
        if self.trend == 1:
            self.psar = min(prev + self.af * (self.ep - prev), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev + self.af * (self.ep - prev), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar


class _McGinley:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, src: float) -> float | None:
        if self.v is None:
            self.v = src
            return self.v
        denom = self.length * pow(src / self.v, 4) if self.v != 0 else self.length
        self.v = self.v + (src - self.v) / max(1.0, denom)
        return self.v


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


class _Adx:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._adx = _Rma(adxlen)
        self._ph = self._pl = self._pc = None
        self.adx = 0.0

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up, down = h - self._ph, self._pl - l
        p_dm = up if up > down and up > 0 else 0.0
        m_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(p_dm)
        minus = self._minus.update(m_dm)
        self._ph, self._pl, self._pc = h, l, c
        if None in (trur, plus, minus) or trur == 0:
            return None
        p = 100.0 * plus / trur
        m = 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx = self._adx.update(dx)
        if adx is not None:
            self.adx = adx
        return adx
STRATEGY_SLUG = "tv-kc-brk-0413a"


class KcBrk0413aConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kc_len: PositiveInt = 22
    kc_mult: PositiveFloat = 2.0
    ema_len: PositiveInt = 220
    adx_thresh: PositiveFloat = 20.0
    vol_len: PositiveInt = 18
    rsi_len: PositiveInt = 14
    sl_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class KcBrk0413a(Strategy):
    def __init__(self, config: KcBrk0413aConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._vols: deque[float] = deque(maxlen=128)
        self._kc_ema: float | None = None
        self._trend_ema: float | None = None
        self._atr = _AtrRma(10)
        self._atr_sl = _AtrRma(14)
        self._adx = _Adx(14, 14)
        self._rsi = _RsiWilder(int(config.rsi_len))
        self._prev_c: float | None = None
        self._stop_price = 0.0
        self._last_trade_ts = 0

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
        vol = float(bar.volume) if bar.volume else 0.0
        self._closes.append(c)
        self._vols.append(vol)
        self._kc_ema = ema_step(self._kc_ema, c, int(self.config.kc_len))
        self._trend_ema = ema_step(self._trend_ema, c, int(self.config.ema_len))
        atr10 = self._atr.update(h, l, c)
        atr14 = self._atr_sl.update(h, l, c)
        adx = self._adx.update(h, l, c)
        rsi = self._rsi.update(c)
        if (
            self._kc_ema is None
            or self._trend_ema is None
            or atr10 is None
            or atr14 is None
            or adx is None
            or rsi is None
            or self._prev_c is None
        ):
            self._prev_c = c
            return
        upper = self._kc_ema + atr10 * float(self.config.kc_mult)
        lower = self._kc_ema - atr10 * float(self.config.kc_mult)
        vol_avg = sma_tail(self._vols, int(self.config.vol_len))
        vol_ok = vol_avg is not None and vol > vol_avg
        long_cond = (
            crossed_over(self._prev_c, upper, c, upper)
            and vol_ok
            and c > self._trend_ema
            and rsi > 50
            and adx > float(self.config.adx_thresh)
        )
        short_cond = (
            crossed_under(self._prev_c, lower, c, lower)
            and vol_ok
            and c < self._trend_ema
            and rsi < 50
            and adx > float(self.config.adx_thresh)
        )
        cooldown = (bar.ts_event - self._last_trade_ts) > 4 * 3_600_000_000_000
        if self.portfolio.is_net_long(iid):
            if l <= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = 0.0
        if self.portfolio.is_net_short(iid):
            if h >= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._stop_price = 0.0
        if long_cond and cooldown and not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid):
            self._open(c, OrderSide.BUY)
            self._stop_price = c - atr14 * float(self.config.sl_mult)
            self._last_trade_ts = bar.ts_event
        if short_cond and cooldown and not self.portfolio.is_net_short(iid) and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.SELL)
            self._stop_price = c + atr14 * float(self.config.sl_mult)
            self._last_trade_ts = bar.ts_event
        self._prev_c = c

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
