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
from datetime import datetime, timedelta, timezone
from math import exp, floor


def crossed_over(pa: float, pb: float, a: float, b: float) -> bool:
    return pa <= pb and a > b


def crossed_under(pa: float, pb: float, a: float, b: float) -> bool:
    return pa >= pb and a < b


def sma_tail(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    return sum(window) / len(window)


def ema_step(prev: float | None, value: float, length: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (length + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _Ema:
    def __init__(self, length: int) -> None:
        self.length = length
        self.v: float | None = None

    def update(self, x: float) -> float:
        if self.v is None:
            self.v = x
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.v = alpha * x + (1.0 - alpha) * self.v
        return self.v


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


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


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def ready(self) -> bool:
        return self.value is not None


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._ph = self._pl = self._pc = None
        self.adx = 0.0
        self.ready = False

    def update(self, h: float, l: float, c: float) -> None:
        if self._ph is None:
            self._ph, self._pl, self._pc = h, l, c
            return
        up = h - self._ph
        down = self._pl - l
        plus_dm = up if up > down and up > 0 else 0.0
        minus_dm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._pc), abs(l - self._pc))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._ph, self._pl, self._pc = h, l, c
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self.ready = True


class _RsiWilder:
    def __init__(self, n: int) -> None:
        self.n = n
        self.avg_gain = self.avg_loss = None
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


def _stoch_k(cs: list[float], hs: list[float], ls: list[float], length: int) -> float | None:
    if len(cs) < length:
        return None
    w_h, w_l, w_c = hs[-length:], ls[-length:], cs[-length:]
    hi, lo = max(w_h), min(w_l)
    if hi == lo:
        return 50.0
    return 100.0 * (w_c[-1] - lo) / (hi - lo)


def _bar_reversal_pos(ohlc: list[tuple[float, float, float, float]], prev: float) -> float:
    if len(ohlc) < 3:
        return prev
    o2, h2, l2, c2 = ohlc[-3]
    o1, h1, l1, c1 = ohlc[-2]
    o0, h0, l0, c0 = ohlc[-1]
    if o2 > c2 and h1 < h2 and l1 < l2 and l0 > l1 and h0 > h1:
        return 1.0
    if o2 < c2 and h1 > h2 and l1 > l2 and h0 < h1 and l0 < l1:
        return -1.0
    return prev
STRATEGY_SLUG = "tv-ichi-adx-4vbpg"


class IchiAdx4vbpgConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan: PositiveInt = 9
    kijun: PositiveInt = 26
    ssb: PositiveInt = 52
    displacement: PositiveInt = 26
    adx_len: PositiveInt = 14
    adx_smooth: PositiveInt = 14
    adx_min: PositiveFloat = 20.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class IchiAdx4vbpg(Strategy):
    def __init__(self, config: IchiAdx4vbpgConfig) -> None:
        super().__init__(config)
        self.instrument = None
        d = int(config.displacement)
        self._tenkan = _DonchianMid(int(config.tenkan))
        self._kijun = _DonchianMid(int(config.kijun))
        self._ssb = _DonchianMid(int(config.ssb))
        self._dmi = _DmiAdx(int(config.adx_len), int(config.adx_smooth))
        self._sa: deque[float] = deque(maxlen=d + 1)
        self._sb: deque[float] = deque(maxlen=d + 1)
        self._closes: deque[float] = deque(maxlen=d + 1)
        self._prev_close: float | None = None
        self._prev_kijun: float | None = None
        self._prev_buy123 = False
        self._prev_sell123 = False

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
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        pc, pk = self._prev_close, self._prev_kijun
        self._tenkan.update(h, l)
        self._kijun.update(h, l)
        self._ssb.update(h, l)
        self._dmi.update(h, l, c)
        self._closes.append(c)
        if (
            not self._tenkan.ready
            or not self._kijun.ready
            or not self._ssb.ready
            or not self._dmi.ready
            or len(self._closes) < self._closes.maxlen
            or pc is None
            or pk is None
        ):
            self._prev_close = c
            self._prev_kijun = self._kijun.value
            return
        tenkan = self._tenkan.value
        kijun = self._kijun.value
        ssb = self._ssb.value
        assert tenkan is not None and kijun is not None and ssb is not None
        sa = (tenkan + kijun) / 2.0
        self._sa.append(sa)
        self._sb.append(ssb)
        ssa = self._sa[0]
        ssb_d = self._sb[0]
        cloud_top, cloud_bot = max(ssa, ssb_d), min(ssa, ssb_d)
        chikou = self._closes[0]
        buy123 = c >= cloud_top and tenkan - kijun >= 0.001 and sa > ssb
        buy5 = buy123 and self._dmi.adx > float(self.config.adx_min) and c - chikou >= 0.001 and not self._prev_buy123
        sell123 = c <= cloud_bot and kijun - tenkan >= 0.001 and sa < ssb
        sell5 = sell123 and self._dmi.adx > float(self.config.adx_min) and c <= chikou and not self._prev_sell123
        long_exit = pc >= pk and c < kijun
        short_exit = pc <= pk and c > kijun
        self._prev_buy123, self._prev_sell123 = buy123, sell123
        self._prev_close, self._prev_kijun = c, kijun
        iid = self.config.instrument_id
        if buy5 and not self.portfolio.is_net_long(iid):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not long_exit:
                self._open(c, OrderSide.BUY)
        if sell5 and not self.portfolio.is_net_short(iid):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid, reduce_only=True)
            if not short_exit:
                self._open(c, OrderSide.SELL)
        if self.portfolio.is_net_long(iid) and long_exit:
            self.close_all_positions(iid, reduce_only=True)
        if self.portfolio.is_net_short(iid) and short_exit:
            self.close_all_positions(iid, reduce_only=True)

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
