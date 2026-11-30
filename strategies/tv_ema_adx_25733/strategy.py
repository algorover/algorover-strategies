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

from collections import deque
from datetime import datetime, timedelta, timezone


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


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


class _Atr:
    def __init__(self, n: int) -> None:
        self._r = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._r.update(tr)


class _Rsi:
    def __init__(self, length: int) -> None:
        self._g = _Rma(length)
        self._l = _Rma(length)
        self._pc: float | None = None

    def update(self, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        ch = c - self._pc
        self._pc = c
        g = self._g.update(max(ch, 0.0))
        lo = self._l.update(max(-ch, 0.0))
        if g is None or lo is None:
            return None
        if lo == 0:
            return 100.0
        if g == 0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + g / lo)


class _Adx:
    def __init__(self, di_len: int, adx_len: int) -> None:
        self._tr = _Rma(di_len)
        self._pdm = _Rma(di_len)
        self._mdm = _Rma(di_len)
        self._adx = _Rma(adx_len)
        self._pc: tuple[float, float, float] | None = None
        self.adx: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = (h, l, c)
            return None
        ph, pl, pc = self._pc
        self._pc = (h, l, c)
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        tr_v, pdm_v, mdm_v = self._tr.update(tr), self._pdm.update(pdm), self._mdm.update(mdm)
        if None in (tr_v, pdm_v, mdm_v) or tr_v == 0:
            return self.adx
        pdi = 100 * pdm_v / tr_v
        mdi = 100 * mdm_v / tr_v
        dx = abs(pdi - mdi) / max(pdi + mdi, 1e-12) * 100
        self.adx = self._adx.update(dx)
        return self.adx


class _VwapDay:
    def __init__(self) -> None:
        self._day: int | None = None
        self._pv = self._vol = 0.0
        self.value: float | None = None

    def step(self, day_key: int, typical: float, vol: float) -> float | None:
        if self._day != day_key:
            self._day = day_key
            self._pv = self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


def _utc_day_key(ts_ns: int) -> int:
    return int(datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc).strftime("%Y%m%d"))


def _utc_dom(ts_ns: int) -> int:
    return datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc).day


def _rsi2(closes: deque[float]) -> float | None:
    if len(closes) < 3:
        return None
    gains = losses = 0.0
    for i in range(-2, 0):
        d = closes[i] - closes[i - 1]
        if d >= 0:
            gains += d
        else:
            losses -= d
    avg = (gains + losses) / 2.0
    if avg == 0:
        return 50.0
    rs = gains / max(losses, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _hist_value(hist: list[float], bars_ago: int) -> float | None:
    if bars_ago < 0 or bars_ago >= len(hist):
        return None
    return hist[-1 - bars_ago]


def _barssince(cond_hist: list[bool]) -> int:
    for i in range(len(cond_hist) - 1, -1, -1):
        if cond_hist[i]:
            return len(cond_hist) - 1 - i
    return len(cond_hist)


def _blocked_holiday_yyyymmdd(dk: int) -> bool:
    # subset: New Year, Christmas, US Thanksgiving 4th Thu approx, Good Friday sample 2020-2030
    blocked = {
        20200101, 20200703, 20201126, 20201225,
        20210101, 20210704, 20211125, 20211225,
        20220101, 20220704, 20221124, 20221225,
        20230101, 20230704, 20231123, 20231225,
        20240101, 20240704, 20241128, 20241225,
        20250101, 20250704, 20251127, 20251225,
    }
    return dk in blocked
STRATEGY_SLUG = "tv-ema-adx-25733"


class EmaAdx25733Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_adx_filter: bool = False
    adx_threshold: PositiveFloat = 20.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0


class EmaAdx25733(Strategy):
    def __init__(self, config: EmaAdx25733Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._e5 = _Ema(5)
        self._e8 = _Ema(8)
        self._e13 = _Ema(13)
        self._adx = _Adx(14, 14)
        self._pe5: float | None = None
        self._pe8: float | None = None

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
        e5, e8, e13 = self._e5.update(c), self._e8.update(c), self._e13.update(c)
        adx = self._adx.update(h, l, c)
        if None in (e5, e8, e13):
            self._pe5, self._pe8 = e5, e8
            return
        cross_up = self._pe5 is not None and self._pe8 is not None and self._pe5 <= self._pe8 and e5 > e8
        cross_dn = self._pe5 is not None and self._pe8 is not None and self._pe5 >= self._pe8 and e5 < e8
        adx_ok = adx is not None and adx > float(self.config.adx_threshold)
        use = bool(self.config.use_adx_filter)
        long_e = cross_up and (not use or adx_ok)
        short_e = cross_dn and (not use or adx_ok)
        if long_e and self.portfolio.is_flat(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        if short_e and self.portfolio.is_flat(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and c < e13:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and c > e13:
            self.close_all_positions(iid, reduce_only=True)
        self._pe5, self._pe8 = e5, e8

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
