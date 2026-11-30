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

from datetime import datetime, timezone
from math import sqrt


def sma_tail(values, length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / len(window)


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

    def update(self, src: float, h: float, l: float) -> tuple[float | None, bool, bool]:
        atr = self.atr.update(h, l, src)
        if atr is None:
            return None, self.uptrend, False
        atr_m = atr * self.factor
        prev_uptrend = self.uptrend
        if not self._seeded:
            self.max_v = self.min_v = src
            self.stop = src
            self._seeded = True
            return self.stop, self.uptrend, False
        self.max_v = max(self.max_v, src)
        self.min_v = min(self.min_v, src)
        if self.uptrend:
            self.stop = max(self.stop, self.max_v - atr_m)
        else:
            self.stop = min(self.stop, self.min_v + atr_m)
        self.uptrend = src - self.stop >= 0.0
        flipped = self.uptrend != prev_uptrend
        if flipped:
            self.max_v = self.min_v = src
            self.stop = self.max_v - atr_m if self.uptrend else self.min_v + atr_m
        return self.stop, self.uptrend, flipped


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


class _ObvMacd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self.fast, self.slow, self.sig = fast, slow, sig
        self.obv = 0.0
        self.prev_close: float | None = None
        self.ema_f: float | None = None
        self.ema_s: float | None = None
        self.ema_sig: float | None = None
        self.delta: float | None = None
        self.prev_delta: float | None = None

    def update(self, c: float, vol: float) -> tuple[float | None, float | None]:
        if self.prev_close is not None:
            ch = c - self.prev_close
            if ch > 0:
                self.obv += vol
            elif ch < 0:
                self.obv -= vol
        self.prev_close = c
        self.ema_f = ema_step(self.ema_f, self.obv, self.fast)
        self.ema_s = ema_step(self.ema_s, self.obv, self.slow)
        if self.ema_f is None or self.ema_s is None:
            return None, self.prev_delta
        macd = self.ema_f - self.ema_s
        self.ema_sig = ema_step(self.ema_sig, macd, self.sig)
        if self.ema_sig is None:
            return None, self.prev_delta
        prev = self.delta
        self.delta = macd - self.ema_sig
        self.prev_delta = prev
        return self.delta, prev


class _MagnetState:
    def __init__(self, piv_len: int, atr_len: int, zone_atr: float, max_zones: int, sig_win: int, range_len: int, use_spring: bool) -> None:
        self.piv_len = piv_len
        self.atr = _AtrRma(atr_len)
        self.zone_atr = zone_atr
        self.max_zones = max_zones
        self.sig_win = sig_win
        self.range_len = range_len
        self.use_spring = use_spring
        self.highs: list[float] = []
        self.lows: list[float] = []
        self.closes: list[float] = []
        self.opens: list[float] = []
        self.demand: list[float] = []
        self.supply: list[float] = []
        self.is_up = False
        self.hi_p: float | None = None
        self.lo_p: float | None = None
        self.bull_sw_bar: int | None = None
        self.bull_sw_low: float | None = None
        self.bull_sw_lvl: float | None = None
        self.bear_sw_bar: int | None = None
        self.bear_sw_high: float | None = None
        self.bear_sw_lvl: float | None = None
        self.bar_idx = -1
        self.prev_close: float | None = None

    def _zone_h(self, atr_v: float) -> float:
        return atr_v * self.zone_atr

    def _add_zone(self, lvl: float, side: int, atr_v: float) -> None:
        arr = self.demand if side == 1 else self.supply
        zh = self._zone_h(atr_v)
        for z in arr:
            if abs(z - lvl) <= 0.3 * atr_v:
                arr[arr.index(z)] = (z + lvl) / 2.0
                return
        arr.append(lvl)
        while len(arr) > self.max_zones:
            arr.pop(0)

    def _pivot_high(self) -> float | None:
        n = self.piv_len
        if len(self.highs) < 2 * n + 1:
            return None
        mid = len(self.highs) - n - 1
        h = self.highs[mid]
        for i in range(mid - n, mid):
            if self.highs[i] >= h:
                return None
        for i in range(mid + 1, mid + n + 1):
            if self.highs[i] >= h:
                return None
        return h

    def _pivot_low(self) -> float | None:
        n = self.piv_len
        if len(self.lows) < 2 * n + 1:
            return None
        mid = len(self.lows) - n - 1
        lv = self.lows[mid]
        for i in range(mid - n, mid):
            if self.lows[i] <= lv:
                return None
        for i in range(mid + 1, mid + n + 1):
            if self.lows[i] <= lv:
                return None
        return lv

    def nearest_target(self, direction: int, min_dist: float, close: float, atr_v: float) -> float | None:
        zh = self._zone_h(atr_v)
        arr = self.supply if direction == 1 else self.demand
        best: float | None = None
        for lvl in arr:
            edge = lvl - zh / 2 if direction == 1 else lvl + zh / 2
            d = (edge - close) * direction
            if d >= min_dist:
                if best is None or d < (best - close) * direction:
                    best = edge
        return best

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float | None, bool, bool, float | None, float | None]:
        self.bar_idx += 1
        self.highs.append(h)
        self.lows.append(l)
        self.closes.append(c)
        self.opens.append(o)
        atr_v = self.atr.update(h, l, c)
        if atr_v is None or self.prev_close is None:
            self.prev_close = c
            return None, False, False, None, None
        pc = self.prev_close
        self.prev_close = c
        ph = self._pivot_high()
        pl = self._pivot_low()
        if ph is not None:
            self.hi_p = ph
        if pl is not None:
            self.lo_p = pl
        if self.hi_p is not None and crossed_over(pc, self.hi_p, c, self.hi_p):
            self.is_up = True
            self.hi_p = None
        if self.lo_p is not None and crossed_under(pc, self.lo_p, c, self.lo_p):
            self.is_up = False
            self.lo_p = None
        zh = self._zone_h(atr_v)
        if ph is not None:
            self._add_zone(ph, -1, atr_v)
        if pl is not None:
            self._add_zone(pl, 1, atr_v)
        for i in range(len(self.demand) - 1, -1, -1):
            z = self.demand[i]
            if l < z - zh / 2:
                if self.bull_sw_bar is None or self.bar_idx - self.bull_sw_bar > self.sig_win:
                    self.bull_sw_bar = self.bar_idx
                    self.bull_sw_low = l
                    self.bull_sw_lvl = z + zh / 2
                else:
                    self.bull_sw_low = min(self.bull_sw_low or l, l)
                self.demand.pop(i)
        for i in range(len(self.supply) - 1, -1, -1):
            z = self.supply[i]
            if h > z + zh / 2:
                if self.bear_sw_bar is None or self.bar_idx - self.bear_sw_bar > self.sig_win:
                    self.bear_sw_bar = self.bar_idx
                    self.bear_sw_high = h
                    self.bear_sw_lvl = z - zh / 2
                else:
                    self.bear_sw_high = max(self.bear_sw_high or h, h)
                self.supply.pop(i)
        if self.use_spring and len(self.lows) > self.range_len:
            r_lo = min(self.lows[-(self.range_len + 1) : -1])
            r_hi = max(self.highs[-(self.range_len + 1) : -1])
            if l < r_lo and c > r_lo:
                if self.bull_sw_bar is None or self.bar_idx - self.bull_sw_bar > self.sig_win:
                    self.bull_sw_bar = self.bar_idx
                    self.bull_sw_low = l
                    self.bull_sw_lvl = r_lo
                else:
                    self.bull_sw_low = min(self.bull_sw_low or l, l)
            if h > r_hi and c < r_hi:
                if self.bear_sw_bar is None or self.bar_idx - self.bear_sw_bar > self.sig_win:
                    self.bear_sw_bar = self.bar_idx
                    self.bear_sw_high = h
                    self.bear_sw_lvl = r_hi
                else:
                    self.bear_sw_high = max(self.bear_sw_high or h, h)
        if self.bull_sw_bar is not None and self.bar_idx > self.bull_sw_bar and self.bar_idx - self.bull_sw_bar <= self.sig_win:
            self.bull_sw_low = min(self.bull_sw_low or l, l)
        if self.bear_sw_bar is not None and self.bar_idx > self.bear_sw_bar and self.bar_idx - self.bear_sw_bar <= self.sig_win:
            self.bear_sw_high = max(self.bear_sw_high or h, h)
        gate_long = self.is_up
        gate_short = not self.is_up
        long_sig = (
            self.bull_sw_bar is not None
            and self.bar_idx - self.bull_sw_bar <= self.sig_win
            and c > (self.bull_sw_lvl or c)
            and c > o
            and gate_long
        )
        short_sig = (
            self.bear_sw_bar is not None
            and self.bar_idx - self.bear_sw_bar <= self.sig_win
            and c < (self.bear_sw_lvl or c)
            and c < o
            and gate_short
            and not long_sig
        )
        return atr_v, long_sig, short_sig, self.bull_sw_low, self.bear_sw_high

    def clear_bull(self) -> None:
        self.bull_sw_bar = None
        self.bull_sw_low = None
        self.bull_sw_lvl = None

    def clear_bear(self) -> None:
        self.bear_sw_bar = None
        self.bear_sw_high = None
        self.bear_sw_lvl = None
STRATEGY_SLUG = "tv-buy-only-x9k3b"


class BuyOnlyX9k3bConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hi_len: PositiveInt = 31
    mom_fast: PositiveInt = 10
    mom_slow: PositiveInt = 20
    profit_pct: PositiveFloat = 0.04
    loss_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class BuyOnlyX9k3b(Strategy):
    def __init__(self, config: BuyOnlyX9k3bConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._opens: list[float] = []
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._entry: float | None = None
        self._trail_anchor: float | None = None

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
        o, h, l, c = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._opens.append(o)
        self._highs.append(h)
        self._lows.append(l)
        hl = int(self.config.hi_len)
        mf, ms = int(self.config.mom_fast), int(self.config.mom_slow)
        if len(self._opens) < hl or len(self._highs) < ms + 1 or len(self._lows) < ms + 1:
            return
        H = max(self._opens[-hl:])
        hm = h - self._highs[-mf - 1]
        hl_mom = l - self._lows[-ms - 1]
        prev_hl = self._lows[-ms - 1] - self._lows[-ms - 2] if len(self._lows) > ms + 1 else 0.0
        prev_hm = self._highs[-mf - 1] - self._highs[-mf - 2] if len(self._highs) > mf + 1 else 0.0
        long_cond = crossed_over(prev_hl, prev_hm, hl_mom, hm) and l < H
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            prof = self._entry * (1.0 + float(self.config.profit_pct))
            loss = self._entry * (1.0 - float(self.config.loss_pct))
            self._trail_anchor = max(self._trail_anchor or c, c)
            trail = self._trail_anchor * (1.0 - 0.005)
            if h >= prof or l <= loss or l <= trail:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                self._trail_anchor = None
        if long_cond and not self.portfolio.is_net_long(iid):
            self._open(c, OrderSide.BUY)
            self._entry = c
            self._trail_anchor = c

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
