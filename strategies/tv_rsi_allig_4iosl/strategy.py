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


class _SmaDeque:
    def __init__(self, n: int) -> None:
        self.n = n
        self._vals: deque[float] = deque(maxlen=n + 4)

    def update(self, x: float) -> float | None:
        self._vals.append(x)
        if len(self._vals) < self.n:
            return None
        return sum(list(self._vals)[-self.n :]) / self.n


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


class _HeikinAshi:
    def __init__(self) -> None:
        self.o: float | None = None
        self.c: float | None = None

    def update(self, o: float, h: float, l: float, c: float) -> tuple[float, float, float, float]:
        hc = (o + h + l + c) / 4.0
        ho = (o + c) / 2.0 if self.o is None else (self.o + self.c) / 2.0
        hh = max(h, ho, hc)
        hl = min(l, ho, hc)
        self.o, self.c = ho, hc
        return ho, hh, hl, hc


class _ParabolicSar:
    def __init__(self, start: float, inc: float, maximum: float) -> None:
        self.start = start
        self.inc = inc
        self.maximum = maximum
        self.result: float | None = None
        self.max_min: float | None = None
        self.acceleration: float | None = None
        self.is_below: bool | None = None
        self._bar_i = 0
        self._ha_o: deque[float] = deque(maxlen=8)
        self._ha_h: deque[float] = deque(maxlen=8)
        self._ha_l: deque[float] = deque(maxlen=8)
        self._ha_c: deque[float] = deque(maxlen=8)

    def update_ha(self, o: float, h: float, l: float, c: float) -> float | None:
        self._bar_i += 1
        hc = (o + h + l + c) / 4.0
        prev_o = self._ha_o[-1] if self._ha_o else (o + c) / 2.0
        prev_c = self._ha_c[-1] if self._ha_c else c
        ho = (o + c) / 2.0 if not self._ha_o else (prev_o + prev_c) / 2.0
        hh = max(h, ho, hc)
        hl = min(l, ho, hc)
        self._ha_o.append(ho)
        self._ha_h.append(hh)
        self._ha_l.append(hl)
        self._ha_c.append(hc)
        if len(self._ha_c) < 2:
            return None
        close_mtf = hc
        high_mtf = hh
        low_mtf = hl
        cm1 = self._ha_c[-2]
        lm1 = self._ha_l[-2] if len(self._ha_l) >= 2 else low_mtf
        hm1 = self._ha_h[-2] if len(self._ha_h) >= 2 else high_mtf
        is_first = False
        if self._bar_i == 2:
            if close_mtf > cm1:
                self.is_below = True
                self.max_min = high_mtf
                self.result = lm1
            else:
                self.is_below = False
                self.max_min = low_mtf
                self.result = hm1
            is_first = True
            self.acceleration = self.start
        if self.result is None or self.is_below is None or self.acceleration is None or self.max_min is None:
            return None
        result = self.result + self.acceleration * (self.max_min - self.result)
        is_below = self.is_below
        if is_below:
            if result > low_mtf:
                is_first = True
                is_below = False
                result = max(high_mtf, self.max_min)
                self.max_min = low_mtf
                self.acceleration = self.start
        else:
            if result < high_mtf:
                is_first = True
                is_below = True
                result = min(low_mtf, self.max_min)
                self.max_min = high_mtf
                self.acceleration = self.start
        if not is_first:
            if is_below:
                if high_mtf > self.max_min:
                    self.max_min = high_mtf
                    self.acceleration = min(self.acceleration + self.inc, self.maximum)
            else:
                if low_mtf < self.max_min:
                    self.max_min = low_mtf
                    self.acceleration = min(self.acceleration + self.inc, self.maximum)
        if is_below:
            result = min(result, low_mtf)
            if len(self._ha_l) >= 2:
                result = min(result, self._ha_l[-2])
            if len(self._ha_l) >= 3:
                result = min(result, self._ha_l[-3])
        else:
            result = max(result, high_mtf)
            if len(self._ha_h) >= 2:
                result = max(result, self._ha_h[-2])
            if len(self._ha_h) >= 3:
                result = max(result, self._ha_h[-3])
        self.result = result
        self.is_below = is_below
        return result


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def _ist_session_minutes(ts_ns: int, start_hm: int, end_hm: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("Asia/Kolkata"))
    m = dt.hour * 60 + dt.minute
    return start_hm <= m < end_hm


def _utc_session_minutes(ts_ns: int, start_hm: int, end_hm: int) -> bool:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    m = dt.hour * 60 + dt.minute
    return start_hm <= m < end_hm
STRATEGY_SLUG = "tv-rsi-allig-4iosl"


class RsiAllig4ioslConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    over_bought: PositiveFloat = 70.0
    over_sold: PositiveFloat = 30.0
    jaw_periods: PositiveInt = 5
    teeth_periods: PositiveInt = 13
    lips_periods: PositiveInt = 34
    filter_cross: bool = False
    long_only: bool = True
    sl_pct: PositiveFloat = 0.10
    tp_pct: PositiveFloat = 0.90
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class RsiAllig4iosl(Strategy):
    def __init__(self, config: RsiAllig4ioslConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._jaw = _RsiWilder(int(config.jaw_periods))
        self._teeth = _RsiWilder(int(config.teeth_periods))
        self._lips = _RsiWilder(int(config.lips_periods))
        self._pj = self._pt = self._pl = None
        self._entry: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        jaws = self._jaw.update(c)
        teeth = self._teeth.update(c)
        lips = self._lips.update(c)
        if jaws is None or teeth is None or lips is None or self._pj is None:
            self._pj, self._pt, self._pl = jaws, teeth, lips
            return
        fc = bool(self.config.filter_cross)
        if fc:
            long_sig = crossed_over(self._pt, self._pl, teeth, lips) and jaws > teeth
            short_sig = crossed_under(self._pt, self._pl, teeth, lips) and jaws < teeth
        else:
            long_sig = (
                crossed_over(self._pt, self._pl, teeth, lips) and jaws > lips
            ) or (crossed_over(self._pj, self._pl, jaws, lips) and teeth > lips)
            short_sig = (
                crossed_under(self._pt, self._pl, teeth, lips) and jaws < lips
            ) or (crossed_under(self._pj, self._pl, jaws, lips) and teeth < lips)
        if long_sig and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            self._entry = c
            self._open(c, OrderSide.BUY)
        elif short_sig:
            if bool(self.config.long_only):
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry = None
            elif not self.portfolio.is_net_short(iid):
                if self.portfolio.is_net_long(iid):
                    self.close_all_positions(iid, reduce_only=True)
                self._open(c, OrderSide.SELL)
        ent = self._entry
        if ent is not None and self.portfolio.is_net_long(iid):
            sl, tp = ent * (1.0 - float(self.config.sl_pct)), ent * (1.0 + float(self.config.tp_pct))
            if l <= sl or h >= tp:
                self.close_all_positions(iid, reduce_only=True)
                self._entry = None
        self._pj, self._pt, self._pl = jaws, teeth, lips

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
