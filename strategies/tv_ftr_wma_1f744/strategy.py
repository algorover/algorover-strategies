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
import math


def wma_tail(values: deque[float], length: int) -> float | None:
    if length <= 0 or len(values) < length:
        return None
    window = list(values)[-length:]
    weights = range(1, length + 1)
    den = length * (length + 1) / 2.0
    return sum(w * x for w, x in zip(weights, window)) / den


def _donchian(hs: deque[float], ls: deque[float], n: int) -> float | None:
    if len(hs) < n or len(ls) < n:
        return None
    return (max(list(hs)[-n:]) + min(list(ls)[-n:])) / 2.0


class _VwapSession:
    def __init__(self) -> None:
        self._day: str | None = None
        self._pv = 0.0
        self._vol = 0.0
        self.value: float | None = None

    def update(self, day: str, typical: float, vol: float) -> float | None:
        if self._day != day:
            self._day = day
            self._pv = 0.0
            self._vol = 0.0
        if vol > 0:
            self._pv += typical * vol
            self._vol += vol
        self.value = self._pv / self._vol if self._vol > 0 else typical
        return self.value


class _RsiWilder:
    def __init__(self, n: int, *, src: str = "close") -> None:
        self.n = n
        self.src = src
        self.avg_gain: float | None = None
        self.avg_loss: float | None = None
        self.prev: float | None = None
        self.value: float | None = None
        self._opens: deque[float] = deque(maxlen=n + 260)

    def update(self, o: float, c: float) -> float | None:
        x = o if self.src == "open" else c
        self._opens.append(o)
        if self.prev is None:
            self.prev = x
            return None
        d = x - self.prev
        self.prev = x
        gain = max(d, 0.0)
        loss = max(-d, 0.0)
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

    def at(self, off: int) -> float | None:
        if off >= len(self._opens):
            return None
        # approximate historical RSI via stored opens only for bayes offsets
        return self.value


class _FisherLane:
    def __init__(self, length: int, mult: int) -> None:
        self.length = length
        self.mult = mult
        self.n_value1 = 0.0
        self.n_fish = 0.0
        self.value: float | None = None
        self._prev: float | None = None
        self._hl2: deque[float] = deque(maxlen=length * mult + 4)

    def update(self, h: float, l: float) -> float | None:
        hl2 = (h + l) / 2.0
        self._hl2.append(hl2)
        win = self.length * self.mult
        if len(self._hl2) < win:
            return None
        window = list(self._hl2)[-win:]
        xmax = max(window)
        xmin = min(window)
        if xmax == xmin:
            n_value2 = 0.0
        else:
            n_value1 = 0.33 * 2.0 * ((hl2 - xmin) / (xmax - xmin) - 0.5) + 0.67 * self.n_value1
            if n_value1 > 0.99:
                n_value2 = 0.999
            elif n_value1 < -0.99:
                n_value2 = -0.999
            else:
                n_value2 = n_value1
            self.n_value1 = n_value1
        if abs(1.0 + n_value2) < 1e-9 or abs(1.0 - n_value2) < 1e-9:
            fish = self.n_fish
        else:
            fish = 0.5 * math.log((1.0 + n_value2) / (1.0 - n_value2)) + 0.5 * self.n_fish
        self._prev = self.value
        self.n_fish = fish
        self.value = fish
        return fish

    @property
    def prev(self) -> float | None:
        return self._prev


class _ObvOsc:
    def __init__(self, length: int) -> None:
        self.length = length
        self.cum = 0.0
        self._prev_c: float | None = None
        self._os: deque[float] = deque(maxlen=length + 4)
        self.value: float | None = None
        self._ema: float | None = None

    def update(self, c: float, vol: float) -> float | None:
        if self._prev_c is not None:
            ch = c - self._prev_c
            if ch > 0:
                self.cum += vol
            elif ch < 0:
                self.cum -= vol
        self._prev_c = c
        os = self.cum * 0.01
        self._os.append(os)
        if len(self._os) < self.length:
            return None
        if self._ema is None:
            self._ema = sum(self._os) / len(self._os)
        else:
            alpha = 2.0 / (self.length + 1.0)
            self._ema = alpha * os + (1.0 - alpha) * self._ema
        self.value = os - self._ema
        return self.value


def utc_hour_min(ts_ns: int) -> tuple[int, int]:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc)
    return dt.hour, dt.minute


def in_session(h: int, m: int, start_h: int, end_h: int) -> bool:
    cur = h * 60 + m
    st = start_h * 60
    en = end_h * 60
    return st <= cur < en


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float | None:
        if self.v is None:
            self.v = x
            return self.v
        alpha = 2.0 / (self.length + 1.0)
        self.v = alpha * x + (1.0 - alpha) * self.v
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
STRATEGY_SLUG = "tv-ftr-wma-1f744"


class FtrWma1f744Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fisher_len: PositiveInt = 10
    wma_len: PositiveInt = 10
    obv_len: PositiveInt = 20
    rsi_len: PositiveInt = 14
    rsi_buy: PositiveFloat = 1.66
    rsi_sell: PositiveFloat = 1.0
    obv_bull: PositiveFloat = 0.1
    obv_bear: float = -0.1
    rev_up: PositiveFloat = 0.7
    rev_down: float = -0.7
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class FtrWma1f744(Strategy):
    def __init__(self, config: FtrWma1f744Config) -> None:
        super().__init__(config)
        self.instrument = None
        fl = int(config.fisher_len)
        self._f1 = _FisherLane(fl, 1)
        self._f2 = _FisherLane(fl, 2)
        self._f4 = _FisherLane(fl, 4)
        self._f8 = _FisherLane(fl, 8)
        self._rsi = _RsiWilder(int(config.rsi_len))
        self._closes: deque[float] = deque(maxlen=256)
        self._obv = _ObvOsc(int(config.obv_len))
        self._prev_wma: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        vol = bar.volume.as_double()
        o = bar.open.as_double()
        self._closes.append(c)
        fish = [self._f1.update(h, l), self._f2.update(h, l), self._f4.update(h, l), self._f8.update(h, l)]
        rsi = self._rsi.update(o, c)
        obv = self._obv.update(c, vol)
        wma = wma_tail(self._closes, int(self.config.wma_len))
        if any(f is None for f in fish) or rsi is None or obv is None or wma is None:
            return
        rsi_val = (rsi - 50.0) / 10.0
        if self._prev_wma is None:
            self._prev_wma = wma
            return
        is_bull = wma > self._prev_wma
        is_bear = wma < self._prev_wma
        self._prev_wma = wma
        lanes = [self._f1, self._f2, self._f4, self._f8]
        rising = all(lanes[i].value > (lanes[i].prev or lanes[i].value) for i in range(4))
        falling = all(lanes[i].value < (lanes[i].prev or lanes[i].value) for i in range(4))
        buy = rising and rsi_val > float(self.config.rsi_buy) and is_bull and obv > float(self.config.obv_bull)
        sell = falling and rsi_val < float(self.config.rsi_sell) and is_bear and obv < float(self.config.obv_bear)
        rev_up = rising and rsi_val > float(self.config.rev_up)
        rev_down = falling and rsi_val < float(self.config.rev_down)
        if rev_down and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid, reduce_only=True)
        if rev_up and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid, reduce_only=True)
        if buy:
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        elif sell:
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
