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

from collections import deque
from datetime import datetime, timedelta
from math import atan, degrees, sqrt
from zoneinfo import ZoneInfo


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def wma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    den = length * (length + 1) / 2.0
    return sum(w * j for j, w in enumerate(window, 1)) / den


class _Hull:
    def __init__(self, length: int) -> None:
        self.length = length
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._raws: deque[float] = deque(maxlen=max(4, int(round(sqrt(length))) + 2))
        self.value: float | None = None

    def update(self, c: float) -> float | None:
        self._closes.append(c)
        length = self.length
        if len(self._closes) < length:
            return None
        half = max(1, length // 2)
        series = list(self._closes)
        w1 = series[-half:]
        w2 = series[-length:]
        wm1 = sum(w * j for j, w in enumerate(w1, 1)) / (half * (half + 1) / 2)
        wm2 = sum(w * j for j, w in enumerate(w2, 1)) / (length * (length + 1) / 2)
        raw = 2.0 * wm1 - wm2
        self._raws.append(raw)
        sq = max(1, int(round(sqrt(length))))
        if len(self._raws) < sq:
            return None
        hw = list(self._raws)[-sq:]
        self.value = sum(w * j for j, w in enumerate(hw, 1)) / (sq * (sq + 1) / 2)
        return self.value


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


class _Sma:
    def __init__(self, n: int) -> None:
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.buf.maxlen:
            return None
        return sum(self.buf) / len(self.buf)


class _Wma:
    def __init__(self, n: int) -> None:
        self.n = n
        self.buf: deque[float] = deque(maxlen=n)

    def update(self, x: float) -> float | None:
        self.buf.append(x)
        if len(self.buf) < self.n:
            return None
        window = list(self.buf)
        return sum(w * j for j, w in enumerate(window, 1)) / (self.n * (self.n + 1) / 2)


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
        self._g = _Rma(n)
        self._l = _Rma(n)
        self._pc: float | None = None
        self.value: float | None = None
        self.prev: float | None = None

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
        self.prev = self.value
        if lo == 0:
            self.value = 100.0
        elif g == 0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + g / lo)
        return self.value


class _WilderAdx:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tr = self._pdm = self._mdm = 0.0
        self._dxs: deque[float] = deque(maxlen=length + 2)
        self.adx: float | None = None
        self._ph: float | None = None
        self._pl: float | None = None
        self._pc: float | None = None

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._pc is None:
            self._ph, self._pl, self._pc = h, l, c
            return None
        ph, pl, pc = self._ph, self._pl, self._pc
        self._ph, self._pl, self._pc = h, l, c
        up, dn = h - ph, pl - l
        pdm = up if up > dn and up > 0 else 0.0
        mdm = dn if dn > up and dn > 0 else 0.0
        tr = max(h - l, abs(h - pc), abs(l - pc))
        if self._tr == 0.0:
            self._tr, self._pdm, self._mdm = tr, pdm, mdm
            return None
        self._tr = self._tr - self._tr / self.length + tr
        self._pdm = self._pdm - self._pdm / self.length + pdm
        self._mdm = self._mdm - self._mdm / self.length + mdm
        if self._tr == 0:
            return self.adx
        dip = 100 * self._pdm / self._tr
        dim = 100 * self._mdm / self._tr
        dx = abs(dip - dim) / max(dip + dim, 1e-12) * 100
        self._dxs.append(dx)
        if len(self._dxs) < self.length:
            return None
        self.adx = sum(self._dxs) / len(self._dxs)
        return self.adx


def session_minutes_et(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.hour * 60 + dt.minute


def session_minutes_utc(ts_ns: int) -> int:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("UTC"))
    return dt.hour * 60 + dt.minute


def ny_day_key(ts_ns: int) -> str:
    dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=ZoneInfo("America/New_York"))
    return dt.strftime("%Y-%m-%d")
STRATEGY_SLUG = "tv-bbwp-em-e60f0"


class BbwpEmE60f0Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ema: PositiveInt = 200
    fast_ema: PositiveInt = 50
    bbw_len: PositiveInt = 7
    bbwp_len: PositiveInt = 100
    bbwp_min: PositiveFloat = 20.0
    bbwp_rise_bars: PositiveInt = 2
    bbwp_exit_hi: PositiveFloat = 80.0
    sl_lookback: PositiveInt = 10
    sl_buffer_pct: PositiveFloat = 0.1
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_total_exposure_fraction: PositiveFloat = 0.35
    max_equivalent_leverage: PositiveFloat = 10.0


class BbwpEmE60f0(Strategy):
    def __init__(self, config: BbwpEmE60f0Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._closes: deque[float] = deque(maxlen=512)
        self._lows: deque[float] = deque(maxlen=64)
        self._slow = _Ema(int(config.slow_ema))
        self._fast = _Ema(int(config.fast_ema))
        self._rsi = _Rsi(14)
        self._bbw_hist: deque[float] = deque(maxlen=int(config.bbwp_len) + 4)
        self._bbwp_hist: deque[float] = deque(maxlen=8)
        self._k_prev = self._d_prev = None
        self._active_sl: float | None = None

    def _bbwp(self, c: float) -> float | None:
        length = int(self.config.bbw_len)
        if len(self._closes) < length:
            return None
        basis = sma_tail(list(self._closes), length)
        if basis is None or basis == 0:
            return None
        window = list(self._closes)[-length:]
        var = sum((x - basis) ** 2 for x in window) / length
        bbw = 2.0 * (var ** 0.5) / basis
        self._bbw_hist.append(bbw)
        if len(self._bbw_hist) < 2:
            return None
        vals = sorted(self._bbw_hist)
        rank = sum(1 for v in vals if v <= bbw)
        return rank * 100.0 / len(vals)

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
        self._closes.append(c)
        self._lows.append(l)
        slow = self._slow.update(c)
        fast = self._fast.update(c)
        rsi = self._rsi.update(c)
        if slow is None or fast is None or rsi is None:
            return
        r = rsi
        k = r
        d = (self._d_prev if self._d_prev is not None else k)
        bbwp = self._bbwp(c)
        if bbwp is None:
            return
        self._bbwp_hist.append(bbwp)
        rising = True
        bars = int(self.config.bbwp_rise_bars)
        if bars > 1 and len(self._bbwp_hist) >= bars:
            arr = list(self._bbwp_hist)[-bars:]
            rising = all(arr[i] > arr[i - 1] for i in range(1, len(arr)))
        expanding = bbwp >= float(self.config.bbwp_min) and rising
        stoch_bull = crossed_over(self._k_prev or k, self._d_prev or d, k, d)
        stoch_bear = crossed_under(self._k_prev or k, self._d_prev or d, k, d)
        self._k_prev, self._d_prev = k, d
        swing = min(list(self._lows)[-int(self.config.sl_lookback) :])
        trail_sl = swing * (1.0 - float(self.config.sl_buffer_pct) / 100.0)
        if self.portfolio.is_net_long(iid):
            self._active_sl = max(self._active_sl or trail_sl, trail_sl)
            if l <= self._active_sl or (bbwp >= float(self.config.bbwp_exit_hi) and stoch_bear):
                self.close_all_positions(iid, reduce_only=True)
                self._active_sl = None
        elif self.portfolio.is_flat(iid) and stoch_bull and fast > slow and expanding:
            self._open(c, OrderSide.BUY)
            self._active_sl = trail_sl
        elif self.portfolio.is_flat(iid):
            self._active_sl = None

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
