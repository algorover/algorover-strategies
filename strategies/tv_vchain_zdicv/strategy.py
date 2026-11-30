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

from datetime import datetime
from zoneinfo import ZoneInfo


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def ny_session_minutes(bar_ts_ns: int, start_h: int, start_m: int, end_h: int, end_m: int) -> bool:
    dt = datetime.fromtimestamp(bar_ts_ns / 1_000_000_000, tz=ZoneInfo("UTC")).astimezone(
        ZoneInfo("America/New_York")
    )
    cur = dt.hour * 60 + dt.minute
    return start_h * 60 + start_m <= cur < end_h * 60 + end_m


def utc_day_key(bar_ts_ns: int) -> str:
    dt = datetime.fromtimestamp(bar_ts_ns / 1_000_000_000, tz=ZoneInfo("UTC"))
    return dt.date().isoformat()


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


class _SmaBuf:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        return sum(self._buf) / len(self._buf)


class _Stdev:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, x: float) -> float | None:
        self._buf.append(x)
        if len(self._buf) < self.length:
            return None
        w = list(self._buf)
        m = sum(w) / len(w)
        return sqrt(sum((v - m) ** 2 for v in w) / len(w))


class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self.prev: float | None = None
        self.ag: float | None = None
        self.al: float | None = None

    def update(self, c: float) -> float | None:
        if self.prev is None:
            self.prev = c
            return None
        d = c - self.prev
        self.prev = c
        g, l = max(d, 0.0), max(-d, 0.0)
        if self.ag is None:
            self.ag, self.al = g, l
            return None
        self.ag = (self.ag * (self.length - 1) + g) / self.length
        self.al = (self.al * (self.length - 1) + l) / self.length
        if self.al == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self.ag / self.al)


class _RollingVwap:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None
        self._hist: deque[float] = deque(maxlen=32)

    def reset(self) -> None:
        self._pv = self._vol = 0.0
        self.value = None

    def step(self, day: str, tp: float, vol: float) -> float | None:
        if day != self._day:
            self._day = day
            self.reset()
        if vol > 0:
            self._pv += tp * vol
            self._vol += vol
            self.value = self._pv / self._vol
            self._hist.append(self.value)
        return self.value


class _MacdLeg:
    def __init__(self, fast: int, slow: int, sig: int, use_ema_src: bool) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig_sma = _SmaBuf(sig)
        self._sig_ema = _Ema(sig)
        self._use_ema_src = use_ema_src
        self.line: float | None = None
        self.signal: float | None = None
        self._macd_hist: deque[float] = deque(maxlen=8)

    def update(self, c: float) -> tuple[float | None, float | None]:
        f = self._fast.update(c)
        s = self._slow.update(c)
        if f is None or s is None:
            return None, None
        self.line = f - s
        sig = self._sig_ema.update(self.line) if self._use_ema_src else self._sig_sma.update(self.line)
        if sig is None:
            return self.line, None
        self.signal = sig
        return self.line, self.signal


class _HaState:
    def __init__(self) -> None:
        self.ha_open: float | None = None
        self.ha_close: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float]:
        hc = (o + h + l + c) / 4.0
        ho = (o + c) / 2.0 if self.ha_open is None else (self.ha_open + (self.ha_close or hc)) / 2.0
        self.ha_open, self.ha_close = ho, hc
        return ho, hc
STRATEGY_SLUG = "tv-vchain-zdicv"


class VchainZdicvConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    need_long: bool = True
    need_short: bool = True
    rsi_period: PositiveInt = 14
    rsi_limit: PositiveFloat = 30.0
    rsi_bars: PositiveInt = 3
    use_ocf: bool = True
    open_bars: PositiveInt = 2
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class VchainZdicv(Strategy):
    def __init__(self, config: VchainZdicvConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._ha = _HaState()
        self._rsi = _Rsi(int(config.rsi_period))
        self._rsidn_hist: deque[int] = deque(maxlen=32)
        self._rsiup_hist: deque[int] = deque(maxlen=32)
        self._gbar: deque[int] = deque(maxlen=32)
        self._rbar: deque[int] = deque(maxlen=32)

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
        h, l, c, o = bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), bar.open.as_double()
        ho, hc = self._ha.update(o, h, l, c)
        rsi = self._rsi.update(c)
        if rsi is None:
            return
        uplimit = 100.0 - float(self.config.rsi_limit)
        dnlimit = float(self.config.rsi_limit)
        rsidn = 1 if rsi < dnlimit else 0
        rsiup = 1 if rsi > uplimit else 0
        self._rsidn_hist.append(rsidn)
        self._rsiup_hist.append(rsiup)
        rsidn_ok = max(self._rsidn_hist) == 1 if len(self._rsidn_hist) >= int(self.config.rsi_bars) else False
        rsiup_ok = max(self._rsiup_hist) == 1 if len(self._rsiup_hist) >= int(self.config.rsi_bars) else False
        bar_sign = 1 if hc > ho else (-1 if hc < ho else 0)
        self._gbar.append(1 if bar_sign == 1 else 0)
        self._rbar.append(1 if bar_sign == -1 else 0)
        ob = int(self.config.open_bars)
        open_r_ok = (
            (sum(list(self._gbar)[-ob:]) / ob == 1.0 if len(self._gbar) >= ob else False)
            or not self.config.use_ocf
        )
        open_g_ok = (
            (sum(list(self._rbar)[-ob:]) / ob == 1.0 if len(self._rbar) >= ob else False)
            or not self.config.use_ocf
        )
        up = open_r_ok and rsidn_ok
        dn = open_g_ok and rsiup_ok
        if up and self.config.need_long:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_long(iid):
                self._open(c, OrderSide.BUY)
        if dn and self.config.need_short:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not self.portfolio.is_net_short(iid):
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
