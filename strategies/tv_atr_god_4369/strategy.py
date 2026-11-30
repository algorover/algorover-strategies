from __future__ import annotations
from datetime import timedelta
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

STRATEGY_SLUG = "tv-atr-god-4369"

class _SuperTrend:
    def __init__(self, period, mult):
        self.period=period; self.mult=mult; self._atr=AverageTrueRange(period, ma_type=MovingAverageType.WILDER)
        self.trend=1; self.up=0.0; self.dn=0.0
    def update(self,h,l,c,src):
        self._atr.update_raw(h,l,c); atr=self._atr.value
        if atr is None: return False
        up=src-self.mult*atr; dn=src+self.mult*atr
        up1=self.up if self.up else up; dn1=self.dn if self.dn else dn
        up=up if c<=up1 else max(up,up1); dn=dn if c>=dn1 else min(dn,dn1)
        prev=self.trend; self.trend=1 if prev==-1 and c>dn1 else (-1 if prev==1 and c<up1 else prev)
        self.up, self.dn = up, dn
        return prev != self.trend

class TvAtrGod4369Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36

class TvAtrGod4369(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.instrument=None; self.signal_bar_type=config.bar_type
        self.st1=_SuperTrend(20,2.0); self.st3=_SuperTrend(10,3.0)
        self._long_tp=self._long_sl=self._short_tp=self._short_sl=None
    def on_start(self):
        self.instrument=self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.signal_bar_type, start=self.clock.utc_now()-timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.signal_bar_type)
    def on_bar(self, bar: Bar):
        if bar.bar_type!=self.signal_bar_type or self.instrument is None: return
        h,l,c=bar.high.as_double(),bar.low.as_double(),bar.close.as_double(); src=(h+l)/2
        buy=self.st1.update(h,l,c,src) and self.st1.trend==1
        sell=self.st3.update(h,l,c,src) and self.st3.trend==-1
        tid=self.config.instrument_id
        il=self.portfolio.is_net_long(tid); is_=self.portfolio.is_net_short(tid)
        if il and self._long_sl and l<=self._long_sl or il and self._long_tp and h>=self._long_tp:
            self.close_all_positions(tid, reduce_only=True); return
        if is_ and self._short_sl and h>=self._short_sl or is_ and self._short_tp and l<=self._short_tp:
            self.close_all_positions(tid, reduce_only=True); return
        if self._has_pending(): return
        if buy and not il:
            if is_: self.close_all_positions(tid, reduce_only=True)
            self._enter(OrderSide.BUY,c); self._long_tp=c+3*self.st1._atr.value; self._long_sl=c-3*self.st1._atr.value
        elif sell and not is_:
            if il: self.close_all_positions(tid, reduce_only=True)
            self._enter(OrderSide.SELL,c); self._short_tp=c-3*self.st3._atr.value; self._short_sl=c+3*self.st3._atr.value
    def _has_pending(self):
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
    def _enter(self, side, price):
        qty=self._qty(price)
        if qty is None: return
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=qty))
    def _qty(self, price):
        try:
            snap=account_exposure_snapshot(self.portfolio,self.cache,[self.config.instrument_id],fallback_price=price); c=self.config
            d=capital_fraction_decision(initial_capital=c.initial_capital,leverage=c.leverage,order_fraction=c.order_fraction,max_total_exposure_fraction=c.max_total_exposure_fraction,max_equivalent_leverage=c.max_equivalent_leverage,current_equity=snap.current_equity,current_gross_exposure=snap.current_gross_exposure,reserved_open_order_exposure=snap.reserved_open_order_exposure,price=price,contract_multiplier=float(self.instrument.multiplier))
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
