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


def sma_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(list(values)[-length:]) / length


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


class _Adx:
    def __init__(self, dilen: int, adxlen: int) -> None:
        self._tr = _Rma(dilen)
        self._plus = _Rma(dilen)
        self._minus = _Rma(dilen)
        self._adx = _Rma(adxlen)
        self._ph = self._pl = self._pc = None
        self.adx = 0.0
        self._ready = False

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        up = h - self._ph
        down = self._pl - l
        plus_dm = up if up > down and up > 0 else 0.0
        minus_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus = self._plus.update(plus_dm)
        minus = self._minus.update(minus_dm)
        self._ph, self._pl, self._pc = h, l, c
        if trur is None or plus is None or minus is None or trur == 0:
            return None
        p = 100.0 * plus / trur
        m = 100.0 * minus / trur
        den = p + m
        dx = 100.0 * abs(p - m) / (1.0 if den == 0 else den)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return None
        self.adx = adx_r
        self._ready = True
        return self.adx

    @property
    def initialized(self) -> bool:
        return self._ready


def linreg_channel(closes: list[float], length: int) -> tuple[float, float, float, float] | None:
    if len(closes) < length:
        return None
    window = closes[-length:]
    mid = sum(window) / length
    slope = 0.0
    if length >= 2:
        slope = (sum((i + 1) * window[i] for i in range(length)) - (length + 1) / 2.0 * sum(window)) / (
            sum((i + 1) ** 2 for i in range(length)) - (length + 1) ** 2 / 4.0
        )
    intercept = mid - slope * (length // 2)
    endy = intercept + slope * (length - 1)
    dev = sqrt(sum((window[i] - (slope * (length - i) + intercept)) ** 2 for i in range(length)) / length)
    return intercept, endy, dev, slope

STRATEGY_SLUG = "tv-scalp-trapped-xtviy"

class ScalpTrappedXtviyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    len_a: PositiveInt = 5
    len_b: PositiveInt = 60
    k_b: PositiveInt = 13
    changk: PositiveInt = 15
    rsi_ct: PositiveFloat = 35.0
    rsi_ft: PositiveFloat = 50.0
    exit_if_reason_over: bool = False
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ScalpTrappedXtviy(Strategy):
    def __init__(self, config: ScalpTrappedXtviyConfig) -> None:
        super().__init__(config)
        self.instrument = None
        lb = int(config.len_b) + 2
        la = int(config.len_a) + 2
        ck = int(config.changk) + 2
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._srcs: deque[float] = deque(maxlen=max(lb, la, ck))
        self._stoch_hist: deque[float] = deque(maxlen=int(config.k_b) + 2)
        self._rsi_hist: deque[float] = deque(maxlen=ck)
        self._y_upper_prev = 0.0
        self._y_lower_prev = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        h, l = bar.high.as_double(), bar.low.as_double()
        src = (h + l) / 2.0
        self._highs.append(h)
        self._lows.append(l)
        self._srcs.append(src)
        n_b = int(self.config.len_b)
        if len(self._highs) < n_b:
            return
        lo = min(list(self._lows)[-n_b:])
        hi = max(list(self._highs)[-n_b:])
        c = self._srcs[-1]
        stoch = 50.0 if hi == lo else 100.0 * (c - lo) / (hi - lo)
        self._stoch_hist.append(stoch)
        y_k = sma_tail(self._stoch_hist, int(self.config.k_b))
        rsi = rsi_from_closes(self._srcs, int(self.config.len_a))
        if y_k is None or rsi is None:
            return
        self._rsi_hist.append(rsi)
        ck = int(self.config.changk)
        if ck > 1 and len(self._rsi_hist) >= ck:
            rsi_pull = float(self.config.rsi_ct) - min(list(self._rsi_hist)[-ck:])
            pull_short = 100.0 - float(self.config.rsi_ct) - max(list(self._rsi_hist)[-ck:])
        else:
            rsi_pull = 50.0
            pull_short = -50.0
        y_upper = min(y_k - 50.0, rsi - float(self.config.rsi_ft), rsi_pull)
        y_lower = max(y_k - 50.0, rsi - float(self.config.rsi_ft), pull_short)
        iid = self.config.instrument_id
        if y_upper > 0 and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif self.config.exit_if_reason_over and self.portfolio.is_net_long(iid) and y_upper <= 0 and self._y_upper_prev > 0:
            self.close_all_positions(iid, reduce_only=True)
        if y_lower < 0 and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._open(c, OrderSide.SELL)
        elif self.config.exit_if_reason_over and self.portfolio.is_net_short(iid) and y_lower >= 0 and self._y_lower_prev < 0:
            self.close_all_positions(iid, reduce_only=True)
        self._y_upper_prev = y_upper
        self._y_lower_prev = y_lower

    def _open(self, price: float, side: OrderSide, fraction_scale: float = 1.0) -> None:
        if self.instrument is None:
            return
        try:
            snap = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price
            )
            cfg = self.config
            of = min(1.0, max(0.0, float(cfg.order_fraction) * fraction_scale))
            d = capital_fraction_decision(
                initial_capital=cfg.initial_capital,
                leverage=cfg.leverage,
                order_fraction=of,
                max_total_exposure_fraction=cfg.max_total_exposure_fraction,
                max_equivalent_leverage=cfg.max_equivalent_leverage,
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
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=exc,
            )
