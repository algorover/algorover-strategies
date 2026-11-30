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
STRATEGY_SLUG = "tv-ha-lng-906a6"


class HaLng906a6Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    validation_period: PositiveInt = 3
    take_profit_pct: PositiveFloat = 0.01
    stop_loss_pct: PositiveFloat = 0.25
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HaLng906a6(Strategy):
    def __init__(self, config: HaLng906a6Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._ha = _HeikinAshi()
        self._ha_hist: deque[tuple[float, float]] = deque(maxlen=int(config.validation_period) + 3)
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _is_long_signal(self) -> bool:
        vp = int(self.config.validation_period)
        if len(self._ha_hist) < vp + 1:
            return False
        greens = all(ha_c > ha_o for ha_o, ha_c in list(self._ha_hist)[-vp:])
        prior = list(self._ha_hist)[-(vp + 1)]
        return greens and prior[1] < prior[0]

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
        ha_o, ha_c = self._ha.update(o, h, l, c)
        self._ha_hist.append((ha_o, ha_c))
        if self.portfolio.is_net_long(iid) and self._entry is not None:
            tp = self._entry * (1.0 + float(self.config.take_profit_pct))
            sl = self._entry * (1.0 - float(self.config.stop_loss_pct))
            if h >= tp or l <= sl:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
                return
        if not self.portfolio.is_net_long(iid) and self._is_long_signal():
            self._open(c, OrderSide.BUY)
            self._entry = c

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
