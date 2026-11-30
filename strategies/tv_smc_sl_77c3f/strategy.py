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


class _SuperTrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._atr = _Atr(atr_len)
        self._factor = factor
        self._upper: float | None = None
        self._lower: float | None = None
        self._dir = 1
        self.value: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, int, int]:
        prev_dir = self._dir
        atr = self._atr.update(h, l, c)
        if atr is None:
            return None, prev_dir, self._dir
        hl2 = (h + l) / 2.0
        up = hl2 + self._factor * atr
        dn = hl2 - self._factor * atr
        if self._upper is None:
            self._upper, self._lower = up, dn
        self._upper = min(up, self._upper) if c < self._upper else up
        self._lower = max(dn, self._lower) if c > self._lower else dn
        if self._dir == -1 and c > self._upper:
            self._dir = 1
        elif self._dir == 1 and c < self._lower:
            self._dir = -1
        self.value = self._lower if self._dir == 1 else self._upper
        return self.value, prev_dir, self._dir


class _Psar:
    def __init__(self, start: float, inc: float, mx: float) -> None:
        self.start, self.inc, self.mx = start, inc, mx
        self.af = start
        self.ep = 0.0
        self.psar = 0.0
        self.trend = 0
        self._ready = False

    def update(self, h: float, l: float, c: float) -> float | None:
        if not self._ready:
            self.trend = 1
            self.psar = l
            self.ep = h
            self._ready = True
            return self.psar
        prev_psar, prev_trend = self.psar, self.trend
        if prev_trend == 1:
            self.psar = min(prev_psar + self.af * (self.ep - prev_psar), l)
            if h > self.ep:
                self.ep = h
                self.af = min(self.af + self.inc, self.mx)
            if l < self.psar:
                self.trend = -1
                self.psar = self.ep
                self.ep = l
                self.af = self.start
        else:
            self.psar = max(prev_psar - self.af * (prev_psar - self.ep), h)
            if l < self.ep:
                self.ep = l
                self.af = min(self.af + self.inc, self.mx)
            if h > self.psar:
                self.trend = 1
                self.psar = self.ep
                self.ep = h
                self.af = self.start
        return self.psar


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._ef = self._es = self._esig = None
        self.fast, self.slow, self.sig = fast, slow, sig
        self.line = self.signal = None
        self._pline = self._psig = None

    def update(self, c: float) -> tuple[float | None, float | None, float | None, float | None]:
        self._ef = ema_step(self._ef, c, self.fast)
        self._es = ema_step(self._es, c, self.slow)
        if self._ef is None or self._es is None:
            return None, None, None, None
        line = self._ef - self._es
        self._esig = ema_step(self._esig, line, self.sig)
        prev_line, prev_sig = self._pline, self._psig
        self._pline, self._psig = line, self._esig
        self.line, self.signal = line, self._esig
        return line, self._esig, prev_line, prev_sig


class _StructureTrend:
    def __init__(self, swing_len: int) -> None:
        self.n = swing_len
        self._hs: deque[float] = deque(maxlen=swing_len * 2 + 5)
        self._ls: deque[float] = deque(maxlen=swing_len * 2 + 5)
        self._cs: deque[float] = deque(maxlen=swing_len * 2 + 5)
        self.last_sh: float | None = None
        self.last_sl: float | None = None
        self.dir = 0

    def update(self, h: float, l: float, c: float) -> int:
        self._hs.append(h)
        self._ls.append(l)
        self._cs.append(c)
        n = self.n
        if len(self._hs) < 2 * n + 1:
            return self.dir
        wh = list(self._hs)[-(2 * n + 1) :]
        wl = list(self._ls)[-(2 * n + 1) :]
        ph, pl = wh[n], wl[n]
        if all(ph >= wh[i] for i in range(2 * n + 1)) and any(ph > wh[i] for i in range(2 * n + 1)):
            self.last_sh = ph
        if all(pl <= wl[i] for i in range(2 * n + 1)) and any(pl < wl[i] for i in range(2 * n + 1)):
            self.last_sl = pl
        if self.last_sh is not None and c > self.last_sh:
            self.dir = 1
        if self.last_sl is not None and c < self.last_sl:
            self.dir = -1
        return self.dir


def donchian_mid(hs: deque[float], ls: deque[float], length: int) -> float | None:
    if len(hs) < length:
        return None
    return (max(list(hs)[-length:]) + min(list(ls)[-length:])) / 2.0


def stdev_tail(vals: deque[float], length: int) -> float | None:
    if len(vals) < length:
        return None
    window = list(vals)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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


def cci_from_hlc3(hlc3: deque[float], length: int) -> float | None:
    if len(hlc3) < length:
        return None
    window = list(hlc3)[-length:]
    ma = sum(window) / length
    dev = (sum((x - ma) ** 2 for x in window) / length) ** 0.5
    if dev == 0:
        return 0.0
    return (window[-1] - ma) / (0.015 * dev)

STRATEGY_SLUG = "tv-smc-sl-77c3f"


class SmcSl77c3fConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_len: PositiveInt = 8
    sma_len: PositiveInt = 50
    ob_len: PositiveInt = 20
    sl_pct: PositiveFloat = 2.0
    trade_both: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class SmcSl77c3f(Strategy):
    def __init__(self, config: SmcSl77c3fConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._hs: deque[float] = deque(maxlen=64)
        self._ls: deque[float] = deque(maxlen=64)
        self._closes: deque[float] = deque(maxlen=64)
        self.swing_high: float | None = None
        self.swing_low: float | None = None
        self._sma: float | None = None
        self._stop_price: float | None = None
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._hs.append(h)
        self._ls.append(l)
        self._closes.append(c)
        n = int(self.config.swing_len)
        if len(self._hs) >= n and max(list(self._hs)[-n:]) == h:
            self.swing_high = h
        if len(self._ls) >= n and min(list(self._ls)[-n:]) == l:
            self.swing_low = l
        self._sma = sma_tail(self._closes, int(self.config.sma_len))
        if self.swing_high is None or self.swing_low is None or self._sma is None:
            return
        eq = (self.swing_high + self.swing_low) / 2.0
        ob_hi = max(list(self._hs)[-int(self.config.ob_len) :])
        ob_lo = min(list(self._ls)[-int(self.config.ob_len) :])
        buy = c < eq and c > self.swing_low and c > self._sma and c >= ob_lo
        sell = c > eq and c < self.swing_high and c < self._sma and c <= ob_hi
        iid = self.config.instrument_id
        if self._entry is not None and self._stop_price is not None:
            if self.portfolio.is_net_long(iid) and l <= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = None
            elif self.portfolio.is_net_short(iid) and h >= self._stop_price:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = self._stop_price = None
        if buy and (self.config.trade_both or (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid))):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._entry = c
                self._stop_price = c * (1.0 - float(self.config.sl_pct) / 100.0)
                self._open(c, OrderSide.BUY)
        elif sell and self.config.trade_both:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
                self._entry = c
                self._stop_price = c * (1.0 + float(self.config.sl_pct) / 100.0)
                self._open(c, OrderSide.SELL)
        elif sell and self.portfolio.is_net_long(iid):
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
