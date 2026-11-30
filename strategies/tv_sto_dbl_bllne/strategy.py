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


class _EmaSeed:
    def __init__(self, n: int) -> None:
        self.n = n
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return None
        alpha = 2.0 / (self.n + 1)
        self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _SmaTail:
    def __init__(self, n: int) -> None:
        self.n = n
        self._v: deque[float] = deque(maxlen=n + 4)

    def update(self, x: float) -> float | None:
        self._v.append(x)
        if len(self._v) < self.n:
            return None
        return sum(list(self._v)[-self.n :]) / self.n


def stoch_k(highs: list[float], lows: list[float], close: float, n: int) -> float | None:
    if len(highs) < n or len(lows) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (close - ll) / (hh - ll)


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


def tema_triple(closes: deque[float], period: int) -> float | None:
    if len(closes) < period + 2:
        return None
    e1 = e2 = e3 = None
    for c in closes:
        e1 = ema_step(e1, c, period)
        if e1 is None:
            continue
        e2 = ema_step(e2, e1, period)
        if e2 is None:
            continue
        e3 = ema_step(e3, e2, period)
    if e1 is None or e2 is None or e3 is None:
        return None
    return 3.0 * e1 - 3.0 * e2 + e3


def rising_n(values: deque[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    tail = list(values)[-(n + 1) :]
    return all(tail[i] < tail[i + 1] for i in range(n))


def falling_n(values: deque[float], n: int) -> bool:
    if len(values) < n + 1:
        return False
    tail = list(values)[-(n + 1) :]
    return all(tail[i] > tail[i + 1] for i in range(n))


def ma_variants(closes: deque[float], period: int, ma_type: str) -> float | None:
    if len(closes) < period:
        return None
    series = list(closes)
    if ma_type == "SMA":
        return sum(series[-period:]) / period
    if ma_type == "EMA":
        v = None
        for c in series:
            v = ema_step(v, c, period)
        return v
    if ma_type == "RMA":
        r = _Rma(period)
        out = None
        for c in series:
            out = r.update(c)
        return out if out is not None else r.v
    if ma_type == "WMA":
        w = list(range(1, period + 1))
        window = series[-period:]
        return sum(x * y for x, y in zip(window, w, strict=True)) / sum(w)
    if ma_type == "TEMA":
        return tema_triple(closes, period)
    if ma_type == "DEMA":
        return dema_step(closes, period)
    return sma_tail(closes, period)
STRATEGY_SLUG = "tv-sto-dbl-bllne"


class StoDblBllneConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_len: PositiveInt = 14
    k_smooth: PositiveInt = 3
    d_smooth: PositiveInt = 3
    stoch_ob: PositiveFloat = 80.0
    stoch_os: PositiveFloat = 20.0
    rsi_len: PositiveInt = 14
    rsi_ob: PositiveFloat = 70.0
    rsi_os: PositiveFloat = 30.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class StoDblBllne(Strategy):
    def __init__(self, config: StoDblBllneConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._highs: deque[float] = deque(maxlen=int(config.stoch_len) + 4)
        self._lows: deque[float] = deque(maxlen=int(config.stoch_len) + 4)
        self._closes: deque[float] = deque(maxlen=int(config.stoch_len) + 4)
        self._k_line: deque[float] = deque(maxlen=int(config.d_smooth) + 4)
        self._ks_hist: deque[float] = deque(maxlen=int(config.d_smooth) + 4)
        self._prev_ks = self._prev_ds = self._prev_rsi = None
        self._rsi = _RsiWilder(int(config.rsi_len))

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
        self._highs.append(h)
        self._lows.append(l)
        self._closes.append(c)
        rsi = self._rsi.update(c)
        slen = int(self.config.stoch_len)
        ks_raw = stoch_k(list(self._highs), list(self._lows), c, slen)
        if ks_raw is None:
            return
        self._ks_hist.append(ks_raw)
        if len(self._ks_hist) < int(self.config.k_smooth):
            return
        ks = sum(list(self._ks_hist)[-int(self.config.k_smooth) :]) / int(self.config.k_smooth)
        self._k_line.append(ks)
        if len(self._k_line) < int(self.config.d_smooth):
            return
        ds = sum(list(self._k_line)[-int(self.config.d_smooth) :]) / int(self.config.d_smooth)
        pks, pds, prsi = self._prev_ks, self._prev_ds, self._prev_rsi
        self._prev_ks, self._prev_ds, self._prev_rsi = ks, ds, rsi
        if pks is None or pds is None or rsi is None or prsi is None:
            return
        long_sig = (
            crossed_over(pks, pds, ks, ds)
            and ks < float(self.config.stoch_os)
            and crossed_over(prsi, float(self.config.rsi_os), rsi, float(self.config.rsi_os))
        )
        short_sig = (
            crossed_under(pks, pds, ks, ds)
            and ks > float(self.config.stoch_ob)
            and crossed_under(prsi, float(self.config.rsi_ob), rsi, float(self.config.rsi_ob))
        )
        if long_sig and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif short_sig and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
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
