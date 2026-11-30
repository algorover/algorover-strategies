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
from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def stdev_tail(values: list[float], n: int) -> float | None:
    if len(values) < n:
        return None
    window = values[-n:]
    mean = sum(window) / n
    return math.sqrt(sum((x - mean) ** 2 for x in window) / n)


class _Ema:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        a = 2.0 / (self.n + 1.0)
        self.v = a * x + (1.0 - a) * self.v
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
        self._rma = _Rma(n)
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._pc = c
            return None
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        self._pc = c
        return self._rma.update(tr)


class _Rsi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.v: float | None = None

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
            self.v = 100.0
        else:
            rs = g / lo
            self.v = 100.0 - 100.0 / (1.0 + rs)
        return self.v


class _Macd:
    def __init__(self, fast: int, slow: int, sig: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(sig)
        self.line: float | None = None
        self.signal: float | None = None

    def update(self, x: float) -> tuple[float | None, float | None]:
        f = self._fast.update(x)
        s = self._slow.update(x)
        if f is None or s is None:
            return None, None
        line = f - s
        sig = self._sig.update(line)
        if sig is None:
            return line, None
        self.line, self.signal = line, sig
        return line, sig


class _Dmi:
    def __init__(self, n: int) -> None:
        self.n = n
        self._tr = self._pdm = self._mdm = 0.0
        self._adx_seed: list[float] = []
        self.di_plus = self.di_minus = self.adx = 0.0
        self._ready = False
        self._ph = self._pl = self._pc = None

    def update(self, h: float, l: float, c: float) -> bool:
        if self._pc is None:
            self._ph, self._pl, self._pc = h, l, c
            return False
        ph, pl, pc = self._ph, self._pl, self._pc
        self._ph, self._pl, self._pc = h, l, c
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if self._tr == 0.0:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            return False
        self._tr = self._tr - self._tr / self.n + tr
        self._pdm = self._pdm - self._pdm / self.n + pdm
        self._mdm = self._mdm - self._mdm / self.n + mdm
        if self._tr == 0:
            return self._ready
        self.di_plus = 100.0 * self._pdm / self._tr
        self.di_minus = 100.0 * self._mdm / self._tr
        dx = abs(self.di_plus - self.di_minus) / max(self.di_plus + self.di_minus, 1e-12) * 100.0
        self._adx_seed.append(dx)
        if len(self._adx_seed) < self.n:
            return False
        self.adx = sum(self._adx_seed[-self.n :]) / self.n
        self._ready = True
        return True


class _SupertrendNautilus:
    def __init__(self, mult: float, period: int) -> None:
        self._core = _Atr(period)
        self.mult = mult
        self.dir = 1
        self._up = self._dn = 0.0
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> int:
        atr = self._core.update(h, l, c)
        hl2 = (h + l) / 2.0
        if atr is None:
            self._pc = c
            return self.dir
        up = hl2 - self.mult * atr
        dn = hl2 + self.mult * atr
        if self._pc is not None:
            up = max(up, self._up) if self._pc > self._up else up
            dn = min(dn, self._dn) if self._pc < self._dn else dn
        self._up, self._dn = up, dn
        if c > self._dn:
            self.dir = -1
        elif c < self._up:
            self.dir = 1
        self._pc = c
        return self.dir


def utc_ymd(ts_ns: int) -> tuple[int, int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.year, dt.month, dt.day
STRATEGY_SLUG = "tv-dpo-jubi-f02076"

class DpoJubiF02076Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dpo_len: PositiveInt = 12
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_sig: PositiveInt = 9
    dmi_len: PositiveInt = 14
    fast_ma_len: PositiveInt = 3
    slow_ma_len: PositiveInt = 15
    confirm_window: PositiveInt = 3
    stop_loss_pips: PositiveFloat = 10.0
    pip_size: PositiveFloat = 0.1
    rr_ratio: PositiveFloat = 2.0
    use_tp_rr: bool = False
    close_on_ma_cross: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0


class DpoJubiF02076(Strategy):
    def __init__(self, config: DpoJubiF02076Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._cs: list[float] = []
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_sig))
        self._dmi = _Dmi(int(config.dmi_len))
        self._bar = 0
        self._dpo_up = self._dpo_dn = self._ma_up = self._ma_dn = self._di_up = self._di_dn = None
        self._prev_fast = self._prev_slow = None
        self._prev_pdi = self._prev_mdi = None
        self._long_stop = self._short_stop = None
        self._long_tp = self._short_tp = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _recent(self, last: int | None) -> bool:
        if last is None:
            return False
        return (self._bar - last) <= int(self.config.confirm_window)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self._cs.append(c)
        self._bar += 1
        n = max(int(self.config.dpo_len), int(self.config.slow_ma_len)) + 2
        if len(self._cs) < n:
            return
        basis = sma_tail(self._cs, int(self.config.dpo_len))
        if basis is None:
            return
        dpo = c - basis
        prev_dpo = self._cs[-2] - (sma_tail(self._cs[:-1], int(self.config.dpo_len)) or 0.0)
        dpo_x_up = prev_dpo <= 0.0 and dpo > 0.0
        dpo_x_dn = prev_dpo >= 0.0 and dpo < 0.0
        if dpo_x_up:
            self._dpo_up = self._bar
        if dpo_x_dn:
            self._dpo_dn = self._bar
        fast = sma_tail(self._cs, int(self.config.fast_ma_len))
        slow = sma_tail(self._cs, int(self.config.slow_ma_len))
        if fast is None or slow is None or self._prev_fast is None or self._prev_slow is None:
            self._prev_fast, self._prev_slow = fast, slow
            self._dmi.update(h, l, c)
            self._macd.update(c)
            return
        ma_x_up = self._prev_fast <= self._prev_slow and fast > slow
        ma_x_dn = self._prev_fast >= self._prev_slow and fast < slow
        if ma_x_up:
            self._ma_up = self._bar
        if ma_x_dn:
            self._ma_dn = self._bar
        self._prev_fast, self._prev_slow = fast, slow
        self._dmi.update(h, l, c)
        mline, msig = self._macd.update(c)
        if mline is None or msig is None:
            return
        macd_bull = mline > msig
        macd_bear = mline < msig
        pdi, mdi = self._dmi.di_plus, self._dmi.di_minus
        if self._prev_pdi is not None and self._prev_mdi is not None:
            if crossed_over(self._prev_pdi, self._prev_mdi, pdi, mdi):
                self._di_up = self._bar
            if crossed_under(self._prev_pdi, self._prev_mdi, pdi, mdi):
                self._di_dn = self._bar
        self._prev_pdi, self._prev_mdi = pdi, mdi
        di_bull = pdi > mdi or self._recent(self._di_up)
        di_bear = pdi < mdi or self._recent(self._di_dn)
        bull_sync = (
            self._recent(self._dpo_up)
            and self._recent(self._ma_up)
            and (dpo_x_up or ma_x_up)
        )
        bear_sync = (
            self._recent(self._dpo_dn)
            and self._recent(self._ma_dn)
            and (dpo_x_dn or ma_x_dn)
        )
        long_sig = bull_sync and macd_bull and di_bull
        short_sig = bear_sync and macd_bear and di_bear
        pip = float(self.config.pip_size)
        sl_off = float(self.config.stop_loss_pips) * pip
        if self.portfolio.is_net_long(iid) and self._long_stop and l <= self._long_stop:
            self.close_all_positions(iid, reduce_only=True)
            self._long_stop = self._long_tp = None
        elif self.portfolio.is_net_long(iid) and self._long_tp and h >= self._long_tp:
            self.close_all_positions(iid, reduce_only=True)
            self._long_stop = self._long_tp = None
        if self.portfolio.is_net_short(iid) and self._short_stop and h >= self._short_stop:
            self.close_all_positions(iid, reduce_only=True)
            self._short_stop = self._short_tp = None
        elif self.portfolio.is_net_short(iid) and self._short_tp and l <= self._short_tp:
            self.close_all_positions(iid, reduce_only=True)
            self._short_stop = self._short_tp = None
        if bool(self.config.close_on_ma_cross) and self.portfolio.is_net_long(iid) and ma_x_dn and not short_sig:
            self.close_all_positions(iid, reduce_only=True)
            self._long_stop = self._long_tp = None
        if bool(self.config.close_on_ma_cross) and self.portfolio.is_net_short(iid) and ma_x_up and not long_sig:
            self.close_all_positions(iid, reduce_only=True)
            self._short_stop = self._short_tp = None
        if long_sig:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                stop = slow - sl_off if (slow - sl_off) < c else c - sl_off
                risk = max(c - stop, pip)
                tp = c + risk * float(self.config.rr_ratio) if bool(self.config.use_tp_rr) else None
                self._open(c, OrderSide.BUY)
                self._long_stop, self._long_tp = stop, tp
        elif short_sig:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                stop = slow + sl_off if (slow + sl_off) > c else c + sl_off
                risk = max(stop - c, pip)
                tp = c - risk * float(self.config.rr_ratio) if bool(self.config.use_tp_rr) else None
                self._open(c, OrderSide.SELL)
                self._short_stop, self._short_tp = stop, tp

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
