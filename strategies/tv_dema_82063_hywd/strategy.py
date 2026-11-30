from __future__ import annotations

STRATEGY_SLUG = "tv-dema-82063-hywd"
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

class TvDema82063HywdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dema_short: PositiveInt = 8
    dema_mid: PositiveInt = 20
    dema_long: PositiveInt = 63
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvDema82063Hywd(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.instrument = None
        self._e1s = self._e2s = self._e1m = self._e2m = self._e1l = self._e2l = None
        self._long_c = self._short_c = False

    def on_start(self):
        self.instrument = self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now() - timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)

    def _dema(self, val, e1, e2, n):
        e1 = _ema_step(e1, val, n)
        e2 = _ema_step(e2, e1, n)
        return 2 * e1 - e2, e1, e2

    def on_bar(self, bar: Bar):
        if bar.bar_type != self.config.bar_type or not self.instrument:
            return
        o, h, l, c = bar.open.as_double(), bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        o4 = _ohlc4(o, h, l, c)
        d1, self._e1s, self._e2s = self._dema(o4, self._e1s, self._e2s, self.config.dema_short)
        d2, self._e1m, self._e2m = self._dema(l, self._e1m, self._e2m, self.config.dema_mid)
        d3, self._e1l, self._e2l = self._dema(c, self._e1l, self._e2l, self.config.dema_long)
        if None in (self._e1s, self._e2s, self._e1m, self._e2m, self._e1l, self._e2l):
            return
        long_c = d1 > d2 and d1 > d3
        short_c = d1 < d2 and d1 < d3
        if long_c and not self._long_c:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._open(c, OrderSide.BUY)
        elif short_c and not self._short_c:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._open(c, OrderSide.SELL)
        self._long_c, self._short_c = long_c, short_c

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
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
