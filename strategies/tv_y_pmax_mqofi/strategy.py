from __future__ import annotations
from datetime import timedelta
from collections import deque
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-y-pmax-mqofi"

def crossed_over(p_a,p_b,a,b):
    return p_a<=p_b and a>b

def ema_series(values, period):
    out=[]; prev=None
    alpha=2/(period+1)
    for v in values:
        prev=v if prev is None else alpha*v+(1-alpha)*prev
        out.append(prev)
    return out

class TvYPmaxMqofiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pmax_atr_length: PositiveInt = 10
    pmax_multiplier: PositiveFloat = 3.0
    ma_length: PositiveInt = 13
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36

class TvYPmaxMqofi(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.instrument=None
        self.signal_bar_type=config.bar_type
        self._atr=AverageTrueRange(int(config.pmax_atr_length), ma_type=MovingAverageType.WILDER)
        self._src: deque[float]=deque(maxlen=int(config.ma_length)+5)
        self._pmax=None; self._mavg=None; self._pm=None; self._mm=None
        self._tp_stage=0

    def on_start(self):
        self.instrument=self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.signal_bar_type, start=self.clock.utc_now()-timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar):
        if bar.bar_type!=self.signal_bar_type or self.instrument is None: return
        h,l,c = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        src=(h+l+c)/3
        self._atr.update_raw(h,l,c)
        atr=self._atr.value
        if atr is None: return
        self._src.append(src)
        if len(self._src)<int(self.config.ma_length): return
        mav=sum(self._src)/len(self._src)
        pmax=max(self._src)-float(self.config.pmax_multiplier)*atr if src>mav else min(self._src)+float(self.config.pmax_multiplier)*atr
        long_sig = self._mm is not None and crossed_over(self._mm,self._pm,mav,pmax)
        short_sig = self._mm is not None and mav<pmax and self._mm>=self._pm
        self._pm,self._mm=pmax,mav
        tid=self.config.instrument_id
        is_long=self.portfolio.is_net_long(tid); is_short=self.portfolio.is_net_short(tid)
        if short_sig:
            self._tp_stage=0
            if is_long or is_short: self.close_all_positions(tid, reduce_only=True)
            return
        if long_sig and not is_long and not self._has_pending():
            if is_short: self.close_all_positions(tid, reduce_only=True)
            self._enter(OrderSide.BUY,c)
            self._tp_stage=1
        if is_long and short_sig:
            self._tp_stage=0
            self.close_all_positions(tid, reduce_only=True)
    def _has_pending(self):
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
    def _enter(self, side, price):
        qty=self._qty(price)
        if qty is None: return
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=qty))
    def _qty(self, price):
        try:
            snap=account_exposure_snapshot(self.portfolio,self.cache,[self.config.instrument_id],fallback_price=price)
            c=self.config; d=capital_fraction_decision(initial_capital=c.initial_capital,leverage=c.leverage,order_fraction=c.order_fraction,max_total_exposure_fraction=c.max_total_exposure_fraction,max_equivalent_leverage=c.max_equivalent_leverage,current_equity=snap.current_equity,current_gross_exposure=snap.current_gross_exposure,reserved_open_order_exposure=snap.reserved_open_order_exposure,price=price,contract_multiplier=float(self.instrument.multiplier))
            qty=round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=float(qty),price=price,contract_multiplier=float(self.instrument.multiplier),min_quantity=(float(self.instrument.min_quantity) if self.instrument.min_quantity else None),min_notional=(float(self.instrument.min_notional) if self.instrument.min_notional else None))
        except OrderSizingError as e:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=e); return None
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
        return qty
