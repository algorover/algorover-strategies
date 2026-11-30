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
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        alpha = 2.0 / (self.n + 1)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _Rma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        self.v = (self.v * (self.n - 1) + x) / self.n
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


class _Atr:
    def __init__(self, n: int) -> None:
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        tr = h - l
        if self._pc is not None:
            tr = max(tr, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _HeikinAshi:
    def __init__(self) -> None:
        self.o = self.c = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        hc = (o + h + l + c) / 4.0
        ho = (o + c) / 2.0 if self.o is None else (self.o + self.c) / 2.0
        hh = max(h, ho, hc)
        hl = min(l, ho, hc)
        self.o, self.c = ho, hc
        return ho, hh, hl, hc


class _DemaLag:
    def __init__(self, length: int) -> None:
        self._e1 = _Ema(length)
        self._e2 = _Ema(length)

    def update(self, x: float) -> float | None:
        t1 = self._e1.update(x)
        if t1 is None:
            return None
        t2 = self._e2.update(t1)
        if t2 is None:
            return None
        return 2.0 * t1 - t2


class _V2Hl2SuperTrend:
    def __init__(self, factor: float, atr_len: int) -> None:
        self._atr = _Atr(atr_len)
        self.factor = factor
        self.trend_up = self.trend_down = None
        self.trend = 1
        self.prev_trend = 1
        self.prev_close: float | None = None

    def update(self, h: float, l: float, c: float) -> tuple[float | None, bool, bool]:
        atr = self._atr.update(h, l, c)
        if atr is None or self.trend_up is None:
            hl2 = (h + l) / 2.0
            up = hl2 - self.factor * (atr or 0.0)
            dn = hl2 + self.factor * (atr or 0.0)
            self.trend_up, self.trend_down = up, dn
            self.prev_close = c
            return None, False, False
        hl2 = (h + l) / 2.0
        up = hl2 - self.factor * atr
        dn = hl2 + self.factor * atr
        pc = self.prev_close if self.prev_close is not None else c
        tup, tdn = self.trend_up, self.trend_down
        self.trend_up = max(up, tup) if pc > tup else up
        self.trend_down = min(dn, tdn) if pc < tdn else dn
        self.prev_trend = self.trend
        if c > tdn:
            self.trend = 1
        elif c < tup:
            self.trend = -1
        self.prev_close = c
        buy = self.trend == 1 and self.prev_trend == -1
        sell = self.trend == -1 and self.prev_trend == 1
        tsl = self.trend_up if self.trend == 1 else self.trend_down
        return tsl, buy, sell


def cci_tail(closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window = list(closes)[-length:]
    tp = window[-1]
    mean = sum(window) / length
    md = sum(abs(x - mean) for x in window) / length
    if md == 0:
        return 0.0
    return (tp - mean) / (0.015 * md)


def williams_r(h: float, l: float, c: float, highs: deque[float], lows: deque[float], length: int) -> float | None:
    if len(highs) < length or len(lows) < length:
        return None
    hi = max(list(highs)[-length:])
    lo = min(list(lows)[-length:])
    if hi == lo:
        return -50.0
    return -100.0 * (hi - c) / (hi - lo)


def t3_pine(closes: deque[float], length: int, opt: float) -> float | None:
    if len(closes) < length * 2:
        return None
    e1 = e2 = e3 = e4 = None
    for x in closes:
        e1 = ema_step(e1, x, length)
        if e1 is None:
            continue
        e2 = ema_step(e2, e1, length)
        e3 = ema_step(e3, e2, length) if e2 is not None else e3
        e4 = ema_step(e4, e3, length) if e3 is not None else e4
    if None in (e1, e2, e3, e4):
        return None
    c1 = -opt * opt * opt
    c2 = 3 * opt * opt + 3 * opt * opt * opt
    c3 = -6 * opt * opt - 3 * opt - 3 * opt * opt * opt
    c4 = 1 + 3 * opt + opt * opt * opt + 3 * opt * opt
    return c1 * e4 + c2 * e3 + c3 * e2 + c4 * e1


class _Var:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None
        self._prev: float | None = None
        self._ud: deque[float] = deque(maxlen=9)
        self._dd: deque[float] = deque(maxlen=9)

    def update(self, src: float) -> float | None:
        if self._prev is None:
            self._prev = src
            return None
        ud = max(src - self._prev, 0.0)
        dd = max(self._prev - src, 0.0)
        self._prev = src
        self._ud.append(ud)
        self._dd.append(dd)
        if len(self._ud) < 9:
            return self.v
        s_ud = sum(self._ud)
        s_dd = sum(self._dd)
        cmo = (s_ud - s_dd) / (s_ud + s_dd) if (s_ud + s_dd) else 0.0
        alpha = 2.0 / (self.length + 1)
        self.v = alpha * abs(cmo) * src + (1.0 - alpha * abs(cmo)) * (self.v if self.v is not None else src)
        return self.v


class _OttStack:
    def __init__(self, var_len: int, opt_pct: float, coeff: float) -> None:
        self._var = _Var(var_len)
        self.opt = opt_pct
        self.coeff = coeff
        self.dir = 1
        self.long_stop = self.short_stop = None
        self.ott_up = self.ott_dn = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        mavg = self._var.update(c)
        if mavg is None:
            return None, None
        fark = mavg * self.opt * 0.01
        ls = mavg - fark
        lsp = self.long_stop if self.long_stop is not None else ls
        ls = max(ls, lsp) if mavg > lsp else ls
        ss = mavg + fark
        ssp = self.short_stop if self.short_stop is not None else ss
        ss = min(ss, ssp) if mavg < ssp else ss
        lsp, ssp = ls, ss
        if self.dir == -1 and mavg > ssp:
            self.dir = 1
        elif self.dir == 1 and mavg < lsp:
            self.dir = -1
        mt = lsp if self.dir == 1 else ssp
        ott = mt * (200 + self.opt) / 200 if mavg > mt else mt * (200 - self.opt) / 200
        self.long_stop, self.short_stop = ls, ss
        self.ott_up = ott * (1 + self.coeff)
        self.ott_dn = ott * (1 - self.coeff)
        return self.ott_up, self.ott_dn


def calc_hist_macd(closes: deque[float], fast: int, slow: int, sig: int) -> tuple[float | None, float | None]:
    if len(closes) < slow + sig + 2:
        return None, None
    ef = es = None
    sigs: list[float] = []
    for c in closes:
        ef = ema_step(ef, c, fast)
        es = ema_step(es, c, slow) if ef is not None else es
    if ef is None or es is None:
        return None, None
    macd = ef - es
    hist_vals: list[float] = []
    for c in closes:
        ef2 = ema_step(None, c, fast)
        es2 = ema_step(None, c, slow) if ef2 else None
    ema_f = _Ema(fast)
    ema_s = _Ema(slow)
    macd_hist: list[float] = []
    sig_ema = None
    for c in closes:
        f = ema_f.update(c)
        s = ema_s.update(c)
        if f is None or s is None:
            continue
        m = f - s
        sig_ema = ema_step(sig_ema, m, sig)
        if sig_ema is not None:
            macd_hist.append(m - sig_ema)
    if len(macd_hist) < 2:
        return None, None
    return macd_hist[-1], macd_hist[-2]
STRATEGY_SLUG = "tv-tema-ll-oxxhv"


class TemaLlOxxhvConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    len1: PositiveInt = 25
    len2: PositiveInt = 50
    len3: PositiveInt = 100
    tp_pct: PositiveFloat = 0.5
    sl_pct: PositiveFloat = 1.0
    trade_london: bool = True
    trade_newyork: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class TemaLlOxxhv(Strategy):
    def __init__(self, config: TemaLlOxxhvConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._d1 = _DemaLag(int(config.len1))
        self._d2 = _DemaLag(int(config.len2))
        self._d3 = _DemaLag(int(config.len3))
        self._prev_f = self._prev_s = self._prev_t = None
        self._entry: float | None = None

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
        f = self._d1.update(c)
        s = self._d2.update(c)
        t = self._d3.update(c)
        if f is None or s is None or t is None or self._prev_f is None:
            self._prev_f, self._prev_s, self._prev_t = f, s, t
            return
        iid = self.config.instrument_id
        long_sig = crossed_over(self._prev_f, self._prev_s, f, s) and crossed_over(self._prev_f, self._prev_t, f, t)
        short_sig = crossed_under(self._prev_f, self._prev_s, f, s) and crossed_under(self._prev_f, self._prev_t, f, t)
        if self._entry is not None:
            if self.portfolio.is_net_long(iid):
                tp = self._entry * (1.0 + float(self.config.tp_pct) / 100.0)
                sl = self._entry * (1.0 - float(self.config.sl_pct) / 100.0)
                if c >= tp or c <= sl:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
            elif self.portfolio.is_net_short(iid):
                tp = self._entry * (1.0 - float(self.config.tp_pct) / 100.0)
                sl = self._entry * (1.0 + float(self.config.sl_pct) / 100.0)
                if c <= tp or c >= sl:
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
        if (self.config.trade_london or self.config.trade_newyork) and long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._entry = c
                self._open(c, OrderSide.BUY)
        elif (self.config.trade_london or self.config.trade_newyork) and short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._entry = c
                self._open(c, OrderSide.SELL)
        self._prev_f, self._prev_s, self._prev_t = f, s, t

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
