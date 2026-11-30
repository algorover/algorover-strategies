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


def linreg_tail(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if length == 1:
        return window[-1]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denom = sum((i - x_mean) ** 2 for i in range(length))
    if denom == 0:
        return window[-1]
    slope = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(window)) / denom
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


class _EmaSeed:
    def __init__(self, n: int) -> None:
        self.n = n
        self._seed: list[float] = []
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is not None:
            alpha = 2.0 / (self.n + 1)
            self.v = alpha * x + (1.0 - alpha) * self.v
            return self.v
        self._seed.append(x)
        if len(self._seed) < self.n:
            return None
        self.v = sum(self._seed) / self.n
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


def stoch_k(highs: list[float], lows: list[float], closes: list[float], n: int) -> float | None:
    if len(closes) < n or len(highs) < n or len(lows) < n:
        return None
    hh = max(highs[-n:])
    ll = min(lows[-n:])
    if hh == ll:
        return 50.0
    return 100.0 * (closes[-1] - ll) / (hh - ll)


def pivot_high_at(highs: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(highs) < need:
        return None
    idx = -(right + 1)
    pivot = highs[idx]
    end = idx + right + 1
    window = highs[idx - left :] if end == 0 else highs[idx - left : end]
    if not window:
        return None
    if pivot >= max(window):
        return pivot
    return None


def pivot_low_at(lows: list[float], left: int, right: int) -> float | None:
    need = left + right + 1
    if len(lows) < need:
        return None
    idx = -(right + 1)
    pivot = lows[idx]
    end = idx + right + 1
    window = lows[idx - left :] if end == 0 else lows[idx - left : end]
    if not window:
        return None
    if pivot <= min(window):
        return pivot
    return None


def _ny_minutes(ts: datetime) -> int:
    return ts.hour * 60 + ts.minute


def _in_orb_window(ts: datetime) -> bool:
    m = _ny_minutes(ts)
    return 9 * 60 + 30 <= m < 9 * 60 + 45


def _in_trade_window(ts: datetime) -> bool:
    m = _ny_minutes(ts)
    return 9 * 60 + 45 <= m < 16 * 60
STRATEGY_SLUG = "tv-combo-cog-3pfff"


class ComboCog3pfffConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rev_len: PositiveInt = 20
    k_smooth: PositiveInt = 1
    d_len: PositiveInt = 3
    stoch_level: PositiveFloat = 50.0
    cog_len: PositiveInt = 14
    cog_m: PositiveInt = 5
    cog_pct: PositiveFloat = 1.0
    cog_line: PositiveInt = 1
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class ComboCog3pfff(Strategy):
    def __init__(self, config: ComboCog3pfffConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=256)
        self._highs: deque[float] = deque(maxlen=256)
        self._lows: deque[float] = deque(maxlen=256)
        self._rev_pos = 0.0
        self._cog_pos = 0.0
        self._k_hist: deque[float] = deque(maxlen=32)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def _reversal123(self, c: float) -> float:
        cs = list(self._closes)
        if len(cs) < 4:
            return self._rev_pos
        ln = int(self.config.rev_len)
        raw = stoch_k(list(self._highs), list(self._lows), cs, ln)
        if raw is None:
            return self._rev_pos
        self._k_hist.append(raw)
        ks = int(self.config.k_smooth)
        vf = sum(list(self._k_hist)[-ks:]) / ks if len(self._k_hist) >= ks else raw
        dl = int(self.config.d_len)
        vs = sum(list(self._k_hist)[-dl:]) / dl if len(self._k_hist) >= dl else vf
        lv = float(self.config.stoch_level)
        if cs[-3] < cs[-2] and c > cs[-2] and vf < vs and vf > lv:
            return 1.0
        if cs[-3] > cs[-2] and c < cs[-2] and vf > vs and vf < lv:
            return -1.0
        return self._rev_pos

    def _center_gravity(self, c: float) -> float:
        cs = list(self._closes)
        ln, m = int(self.config.cog_len), int(self.config.cog_m)
        if len(cs) < ln:
            return self._cog_pos
        xlg = linreg_tail(cs, ln, m)
        if xlg is None:
            return self._cog_pos
        pct = float(self.config.cog_pct) / 100.0
        mult = 1 if int(self.config.cog_line) == 1 else 2
        sig_r = xlg + c * pct * mult
        sig_s = xlg - c * pct * mult
        if c > sig_r:
            return 1.0
        if c < sig_s:
            return -1.0
        return self._cog_pos

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        c = bar.close.as_double()
        h, l = bar.high.as_double(), bar.low.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        self._rev_pos = self._reversal123(c)
        self._cog_pos = self._center_gravity(c)
        pos = 0
        if self._rev_pos == 1 and self._cog_pos == 1:
            pos = 1
        elif self._rev_pos == -1 and self._cog_pos == -1:
            pos = -1
        if pos == 0:
            if not (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self.close_all_positions(iid, reduce_only=True)
        elif pos == 1:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        else:
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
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
