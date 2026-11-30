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


class _Macd:
    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._sig = _Ema(signal)
        self.macd: float | None = None
        self.signal: float | None = None

    def update(self, c: float) -> tuple[float | None, float | None]:
        ef = self._fast.update(c)
        es = self._slow.update(c)
        if ef is None or es is None:
            return None, None
        self.macd = ef - es
        self.signal = self._sig.update(self.macd)
        return self.macd, self.signal


def stdev_pop_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


def _donchian_mid(hs: deque[float], ls: deque[float], n: int) -> float | None:
    if len(hs) < n:
        return None
    hh = max(list(hs)[-n:])
    ll = min(list(ls)[-n:])
    return (hh + ll) / 2.0


def t3_tail(closes: deque[float], length: int, b: float = 0.7) -> float | None:
    if len(closes) < length + 10:
        return None
    emas: list[float | None] = [None] * 6
    for c in closes:
        emas[0] = ema_step(emas[0], c, length)
        for i in range(1, 6):
            if emas[i - 1] is not None:
                emas[i] = ema_step(emas[i], emas[i - 1], length)
    if emas[5] is None or emas[4] is None or emas[3] is None or emas[2] is None:
        return None
    c1 = -b * b * b
    c2 = 3 * b * b + 3 * b * b * b
    c3 = -6 * b * b - 3 * b - 3 * b * b * b
    c4 = 1 + 3 * b + b * b * b + 3 * b * b
    return c1 * emas[5] + c2 * emas[4] + c3 * emas[3] + c4 * emas[2]


class _AdxWilder:
    def __init__(self, dilen: int = 14, adxlen: int = 14) -> None:
        self.dilen = dilen
        self.adxlen = adxlen
        self._tr = self._pdm = self._mdm = 0.0
        self._adx: float | None = None
        self._prev_h: float | None = None
        self._prev_l: float | None = None
        self._prev_c: float | None = None
        self._seed = 0

    def update(self, h: float, l: float, c: float) -> float | None:
        if self._prev_c is None:
            self._prev_h, self._prev_l, self._prev_c = h, l, c
            return None
        up = h - self._prev_h
        down = self._prev_l - l
        pdm = up if up > down and up > 0 else 0.0
        mdm = down if down > up and down > 0 else 0.0
        tr = max(h - l, abs(h - self._prev_c), abs(l - self._prev_c))
        self._prev_h, self._prev_l, self._prev_c = h, l, c
        self._seed += 1
        if self._seed <= self.dilen:
            self._tr += tr
            self._pdm += pdm
            self._mdm += mdm
            return None
        self._tr = self._tr - self._tr / self.dilen + tr
        self._pdm = self._pdm - self._pdm / self.dilen + pdm
        self._mdm = self._mdm - self._mdm / self.dilen + mdm
        if self._tr == 0:
            return self._adx
        dip = 100.0 * self._pdm / self._tr
        dim = 100.0 * self._mdm / self._tr
        s = dip + dim
        dx = 100.0 * abs(dip - dim) / (s if s else 1.0)
        if self._adx is None:
            self._adx = dx
        else:
            self._adx = (self._adx * (self.adxlen - 1) + dx) / self.adxlen
        return self._adx
STRATEGY_SLUG = "tv-present-81773"


class Present81773Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    multiplier: PositiveFloat = 1.618
    use_rsi: bool = False
    trade_direction: str = "Both"
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class Present81773(Strategy):
    def __init__(self, config: Present81773Config) -> None:
        super().__init__(config)
        self.instrument = None
        self._trs: deque[float] = deque(maxlen=256)
        self._tp: deque[float] = deque(maxlen=256)
        self._closes: deque[float] = deque(maxlen=8)
        self._present: float = 0.0
        self._present_hist: deque[float] = deque(maxlen=8)
        self._trend_dir = 0
        self._bar_i = 0
        self._last_buy_bar: int | None = None
        self._last_sell_bar: int | None = None
        self._prev_buy_bar: int | None = None
        self._prev_sell_bar: int | None = None
        self._rsi = _Rma(14)
        self._mfi_pos = 0.0
        self._mfi_neg = 0.0
        self._mfi_seed = 0
        self._prev_tp: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def _mfi(self, h: float, l: float, c: float, v: float) -> float | None:
        tp = (h + l + c) / 3.0
        if self._prev_tp is None:
            self._prev_tp = tp
            return None
        raw = tp - self._prev_tp
        self._prev_tp = tp
        self._mfi_seed += 1
        pos = max(raw, 0.0) * v
        neg = max(-raw, 0.0) * v
        if self._mfi_seed < int(self.config.length):
            self._mfi_pos += pos
            self._mfi_neg += neg
            return None
        self._mfi_pos = self._mfi_pos - self._mfi_pos / int(self.config.length) + pos
        self._mfi_neg = self._mfi_neg - self._mfi_neg / int(self.config.length) + neg
        if self._mfi_neg == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + self._mfi_pos / self._mfi_neg)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        iid = self.config.instrument_id
        h, l, c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        v = float(bar.volume) if bar.volume is not None else 0.0
        self._bar_i += 1
        self._closes.append(c)
        tr = h - l
        if len(self._closes) >= 2:
            prev_c = list(self._closes)[-2]
            tr = max(tr, abs(h - prev_c), abs(l - prev_c))
        self._trs.append(tr)
        self._tp.append((h + l + c) / 3.0)
        atr = sma_tail(self._trs, int(self.config.length))
        if atr is None:
            return
        upper_th = l - atr * float(self.config.multiplier)
        lower_th = h + atr * float(self.config.multiplier)
        osc = None
        if bool(self.config.use_rsi):
            osc = self._rsi.update(c)
        else:
            osc = self._mfi(h, l, c, v)
        if osc is None:
            return
        prev_pt = self._present
        if osc >= 50.0:
            self._present = prev_pt if upper_th < prev_pt else upper_th
        else:
            self._present = prev_pt if lower_th > prev_pt else lower_th
        self._present_hist.append(self._present)
        if len(self._present_hist) < 3:
            return
        p0 = list(self._present_hist)[-1]
        p2 = list(self._present_hist)[-3]
        long_sig = p0 > p2 and list(self._present_hist)[-2] <= p2
        short_sig = p0 < p2 and list(self._present_hist)[-2] >= p2
        bars_since_sell = self._bar_i - self._last_sell_bar if self._last_sell_bar is not None else 10**9
        bars_since_buy = self._bar_i - self._last_buy_bar if self._last_buy_bar is not None else 10**9
        previous_buy = (
            self._bar_i - self._prev_buy_bar if self._prev_buy_bar is not None else 10**9
        )
        previous_sell = (
            self._bar_i - self._prev_sell_bar if self._prev_sell_bar is not None else 10**9
        )
        if long_sig:
            self._prev_buy_bar = self._last_buy_bar
            self._last_buy_bar = self._bar_i
        if short_sig:
            self._prev_sell_bar = self._last_sell_bar
            self._last_sell_bar = self._bar_i
        if long_sig and previous_buy > bars_since_sell:
            self._trend_dir = 1
        elif short_sig and previous_sell > bars_since_buy:
            self._trend_dir = -1
        td = str(self.config.trade_direction)
        if self._trend_dir == 1 and td in ("Long", "Both"):
            if self.portfolio.is_net_short(iid):
                self.close_all_positions(iid)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.BUY)
        elif self._trend_dir == -1 and td in ("Short", "Both"):
            if self.portfolio.is_net_long(iid):
                self.close_all_positions(iid)
            if (not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)):
                self._open(c, OrderSide.SELL)
        elif td == "Long" and self._trend_dir == -1 and self.portfolio.is_net_long(iid):
            self.close_all_positions(iid)
        elif td == "Short" and self._trend_dir == 1 and self.portfolio.is_net_short(iid):
            self.close_all_positions(iid)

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
