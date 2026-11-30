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

class _Rsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._up = _Rma(length)
        self._dn = _Rma(length)
        self._prev: float | None = None

    def update(self, c: float) -> float | None:
        if self._prev is None:
            self._prev = c
            return None
        ch = c - self._prev
        self._prev = c
        up = self._up.update(max(ch, 0.0))
        dn = self._dn.update(max(-ch, 0.0))
        if up is None or dn is None:
            return None
        if dn == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + up / dn)


def stdev_tail(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5 if var > 0 else 0.0


class _VwmaEma:
  def __init__(self, n: int) -> None:
    self.n = n
    self.num: float | None = None
    self.den: float | None = None
    self._seed_n: list[float] = []
    self._seed_d: list[float] = []
  def update(self, x: float, vol: float) -> float | None:
    xv, vv = x * vol, vol
    if self.num is None:
      self._seed_n.append(xv)
      self._seed_d.append(vv)
      if len(self._seed_n) < self.n:
        return None
      self.num = sum(self._seed_n) / self.n
      self.den = sum(self._seed_d) / self.n
    else:
      a = 2.0 / (self.n + 1.0)
      self.num = a * xv + (1 - a) * self.num
      self.den = a * vv + (1 - a) * self.den
    if self.den == 0:
      return None
    return self.num / self.den


class _WilderAtr:
  def __init__(self, n: int) -> None:
    self.n = n
    self.v: float | None = None
    self._seed: list[float] = []
    self._pc: float | None = None
  def update(self, h: float, l: float, c: float) -> float | None:
    tr = h - l
    if self._pc is not None:
      tr = max(tr, abs(h - self._pc), abs(l - self._pc))
    self._pc = c
    if self.v is None:
      self._seed.append(tr)
      if len(self._seed) < self.n:
        return None
      self.v = sum(self._seed) / self.n
      return self.v
    self.v = (self.v * (self.n - 1) + tr) / self.n
    return self.v


class _DualVegasSt:
  def __init__(self, atr_n: int, vegas_n: int, mult: float, vol_adj: float) -> None:
    self.atr_n, self.vegas_n, self.mult, self.vol_adj = atr_n, vegas_n, mult, vol_adj
    self._closes: deque[float] = deque(maxlen=vegas_n)
    self._atr = _WilderAtr(atr_n)
    self._prev_upper: float | None = None
    self._prev_lower: float | None = None
    self.trend = 1
    self._prev_trend = 1
  def update(self, h: float, l: float, c: float) -> bool:
    atr = self._atr.update(h, l, c)
    self._closes.append(c)
    if atr is None or len(self._closes) < self.vegas_n:
      return False
    ma = sum(self._closes) / len(self._closes)
    if ma == 0:
      return False
    from math import sqrt
    width = 2 * sqrt(sum((x - ma) ** 2 for x in self._closes) / len(self._closes))
    adj = self.mult + self.vol_adj * (width / ma)
    hlc3 = (h + l + c) / 3.0
    up = hlc3 - adj * atr
    dn = hlc3 + adj * atr
    pu = self._prev_upper if self._prev_upper is not None else up
    pl = self._prev_lower if self._prev_lower is not None else dn
    self._prev_trend = self.trend
    if c > pl:
      self.trend = 1
    elif c < pu:
      self.trend = -1
    if self.trend == 1:
      up = max(up, pu)
    if self.trend == -1:
      dn = min(dn, pl)
    self._prev_upper, self._prev_lower = up, dn
    return True

STRATEGY_SLUG = "tv-holy-rsi-4fpub"


class HolyRsi4fpubConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 0.10
    target_profit_pct: PositiveFloat = 0.20
    strat_mode: str = "Long/Short"
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0


class HolyRsi4fpub(Strategy):
    def __init__(self, config: HolyRsi4fpubConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._rsi = _Rsi(int(config.rsi_length))
        self._prev_rsi: float | None = None
        self._entry_px: float | None = None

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
        c = bar.close.as_double()
        rsi = self._rsi.update(c)
        if rsi is None:
            return
        pr = self._prev_rsi
        self._prev_rsi = rsi
        if pr is None:
            return
        mode = self.config.strat_mode
        strat_val = 0 if mode == "Long/Short" else (1 if mode == "Long Only" else -1)
        iid = self.config.instrument_id
        os_lvl, ob_lvl = float(self.config.oversold), float(self.config.overbought)
        flat = not self.portfolio.is_net_long(iid) and not self.portfolio.is_net_short(iid)
        go_long = strat_val > -1 and crossed_over(pr, os_lvl, rsi, os_lvl) and flat
        go_short = strat_val < 1 and crossed_under(pr, ob_lvl, rsi, ob_lvl) and flat
        if go_long:
            self._open(c, OrderSide.BUY)
            self._entry_px = c
        if go_short:
            self._open(c, OrderSide.SELL)
            self._entry_px = c
        close_long = strat_val > -1 and self.portfolio.is_net_long(iid) and crossed_over(pr, ob_lvl, rsi, ob_lvl)
        close_short = strat_val < 1 and self.portfolio.is_net_short(iid) and crossed_under(pr, os_lvl, rsi, os_lvl)
        if close_long or close_short:
            self.close_all_positions(iid, reduce_only=True)
            self._entry_px = None
            return
        sl, tp = float(self.config.stop_loss_pct), float(self.config.target_profit_pct)
        if self._entry_px is not None:
            if self.portfolio.is_net_long(iid):
                if c <= self._entry_px * (1 - sl) or c >= self._entry_px * (1 + tp):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry_px = None
            elif self.portfolio.is_net_short(iid):
                if c >= self._entry_px * (1 + sl) or c <= self._entry_px * (1 - tp):
                    self.close_all_positions(iid, reduce_only=True)
                    self._entry_px = None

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
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
