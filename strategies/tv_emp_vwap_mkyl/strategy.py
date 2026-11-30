from __future__ import annotations

STRATEGY_SLUG = "tv-emp-vwap-mkyl"
from collections import deque
from datetime import timedelta
from math import log, sqrt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

def _xover(pa, pb, a, b):
    return pa <= pb and a > b

def _xund(pa, pb, a, b):
    return pa >= pb and a < b

def _ema_step(prev, val, n):
    if prev is None:
        return val
    a = 2.0 / (n + 1.0)
    return a * val + (1.0 - a) * prev

def _ohlc4(o, h, l, c):
    return (o + h + l + c) / 4.0

class _UtBotTrail:
  def __init__(self, key, atr_n):
    self.key, self.atr_n = key, atr_n
    self.pc = None
    self.atr = None
    self._seed = 0.0
    self._cnt = 0
    self.stop = None
  def update(self, h, l, c):
    tr = h - l
    if self.pc is not None:
      tr = max(tr, abs(h - self.pc), abs(l - self.pc))
    if self.atr is None:
      self._seed += tr
      self._cnt += 1
      if self._cnt < self.atr_n:
        self.pc = c
        return None
      self.atr = self._seed / self.atr_n
    else:
      self.atr = (self.atr * (self.atr_n - 1) + tr) / self.atr_n
    prev_stop = self.stop
    cmp_stop = prev_stop if prev_stop is not None else 0.0
    nloss = self.key * self.atr
    pc = self.pc if self.pc is not None else c
    if c > cmp_stop and pc > cmp_stop:
      stop = max(cmp_stop, c - nloss)
    elif c < cmp_stop and pc < cmp_stop:
      stop = min(cmp_stop, c + nloss)
    elif c > cmp_stop:
      stop = c - nloss
    else:
      stop = c + nloss
    buy = prev_stop is not None and self.pc is not None and c > stop and self.pc <= prev_stop
    sell = prev_stop is not None and self.pc is not None and c < stop and self.pc >= prev_stop
    self.stop = stop
    self.pc = c
    return buy, sell

class TvEmpVwapMkylConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvEmpVwapMkyl(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.instrument = None
        self._prev = None
        self._rsi = deque(maxlen=30)
        self._k_hist = deque(maxlen=4)
        self._vwap_num = self._vwap_den = 0.0
        self._cum_vol = 0.0
        self._flags = {"vwap_up": False, "vwap_dn": False, "srsi_up": False, "srsi_dn": False, "pp_up": False, "pp_dn": False}
        self._entry: float | None = None

    def _stoch_rsi(self, c):
        self._rsi.append(c)
        if len(self._rsi) < 15:
            return None, None
        vals = list(self._rsi)[-14:]
        lo, hi = min(vals), max(vals)
        st = (c - lo) / (hi - lo) if hi > lo else 0.5
        k_prev = self._k_hist[-1] if self._k_hist else st
        k = (k_prev * 2 + st) / 3.0
        d = (self._k_hist[-1] + k) / 2.0 if self._k_hist else k
        self._k_hist.append(k)
        return k, d

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or not self.instrument:
            return
        o, h, l, c, vol = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double(), float(bar.volume)
        o4 = _ohlc4(o, h, l, c)
        self._vwap_num += o4 * vol
        self._vwap_den += vol
        vwap = self._vwap_num / self._vwap_den if self._vwap_den else o4
        vwap_up = (l < vwap < h) and c > o
        vwap_dn = (h > vwap > l) and c < o
        pp_up = pp_dn = False
        if self._prev:
            ph, pl, pc = self._prev
            pivot = (ph + pl + pc) / 3.0
            s1 = pivot - 0.382 * (ph - pl)
            pp_up = (l < s1 and c > s1) or (l < pivot and c > pivot)
            pp_dn = (h > s1 and c < s1) or (h > pivot and c < pivot)
        k, d = self._stoch_rsi(c)
        s_up = s_dn = False
        if k is not None and d is not None and len(self._k_hist) >= 2:
            kp = self._k_hist[-2]
            s_up = kp < d and k > d
            s_dn = kp > d and k < d
        long_cond = self._flags["srsi_up"] and self._flags["vwap_up"] and self._flags["pp_up"] and self._prev and self._prev[2] > self._prev[0] and c > o
        short_cond = self._flags["srsi_dn"] and self._flags["vwap_dn"] and self._flags["pp_dn"] and self._prev and self._prev[2] < self._prev[0] and c < o
        self._flags = {
            "vwap_up": vwap_up or self._flags["vwap_up"],
            "vwap_dn": vwap_dn or self._flags["vwap_dn"],
            "srsi_up": s_up or self._flags["srsi_up"],
            "srsi_dn": s_dn or self._flags["srsi_dn"],
            "pp_up": pp_up or self._flags["pp_up"],
            "pp_dn": pp_dn or self._flags["pp_dn"],
        }
        if long_cond and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.BUY)
            self._flags = {k: False for k in self._flags}
        elif short_cond and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.SELL)
            self._flags = {k: False for k in self._flags}
        if self._entry is not None:
            entry = self._entry
            if self.portfolio.is_net_long(self.config.instrument_id) and c >= entry * (
                1 + self.config.take_profit_pct / 100
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry = None
            elif self.portfolio.is_net_short(self.config.instrument_id) and c <= entry * (
                1 - self.config.take_profit_pct / 100
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry = None
        self._prev = (h, l, c)

    def _open(self, price: float, side):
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
            qty = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True)
            )
            minimums = validate_order_minimums(
                quantity=float(qty),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity) if self.instrument.min_quantity else None),
                min_notional=(float(self.instrument.min_notional) if self.instrument.min_notional else None),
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
            self._entry = price
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
