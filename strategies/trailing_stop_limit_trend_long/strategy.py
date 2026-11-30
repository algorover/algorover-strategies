from __future__ import annotations

STRATEGY_SLUG = "trailing_stop_limit_trend_long"
from collections import deque
from datetime import timedelta
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

class TrailingStopLimitTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    hold_bars: PositiveInt = 10
    entry_ttl_bars: PositiveInt = 3

class TrailingStopLimitTrendLong(Strategy):
    mode = "trail_limit"
    def __init__(self, config: TrailingStopLimitTrendLongConfig):
        super().__init__(config)
        if len(config.instrument_ids) != len(config.bar_types): raise ValueError("matching markets are required")
        self._bars=[deque(maxlen=80) for _ in config.instrument_ids]; self._bar_index=[0]*len(config.instrument_ids); self._prev=[0]*len(config.instrument_ids); self._expires={}; self._instruments=[]
    def on_start(self):
        self._instruments=[self.cache.instrument(i) for i in self.config.instrument_ids]
        if any(x is None for x in self._instruments): self.stop(); return
        for bt in self.config.bar_types: self.request_bars(bt,start=self.clock.utc_now()-timedelta(days=self.config.warmup_days)); self.subscribe_bars(bt)
    def _orders(self,i):
        kw=dict(instrument_id=self.config.instrument_ids[i],strategy_id=self.id); return list({o.client_order_id:o for o in self.cache.orders_open(**kw)+self.cache.orders_inflight(**kw)}.values())
    def _position(self,i):
        p=self.cache.positions_open(instrument_id=self.config.instrument_ids[i],strategy_id=self.id); return p[0] if p else None
    def _signal(self,i,close):
        x=list(self._bars[i]);
        if self.mode in ('sma','signal_change'):
            return 1 if len(x)>=50 and sum(x[-20:])/20>sum(x[-50:])/50 else 0
        if self.mode=='limit_trend': return 1 if len(x)>=50 and close>sum(x[-50:])/50 else 0
        if len(x)<15: return None
        g=[max(x[j]-x[j-1],0) for j in range(-14,0)]; l=[max(x[j-1]-x[j],0) for j in range(-14,0)]; al=sum(l)/14; return 100 if al==0 else 100-100/(1+(sum(g)/14)/al)
    def _qty(self,i,price):
        inst=self._instruments[i]; s=account_exposure_snapshot(self.portfolio,self.cache,[inst.id],fallback_price=price); c=self.config
        d=capital_fraction_decision(initial_capital=c.initial_capital,leverage=c.leverage,order_fraction=c.order_fraction/len(self.config.instrument_ids),max_total_exposure_fraction=c.max_total_exposure_fraction,max_equivalent_leverage=c.max_equivalent_leverage,current_equity=s.current_equity,current_gross_exposure=s.current_gross_exposure,reserved_open_order_exposure=s.reserved_open_order_exposure,price=price,contract_multiplier=float(inst.multiplier)); return round_order_quantity(raw_quantity=d.raw_quantity,rounder=lambda x:inst.make_qty(x,round_down=True))
    def on_historical_data(self,data):
        if isinstance(data,Bar):
            try: i=self.config.bar_types.index(data.bar_type)
            except ValueError: return
            self._bars[i].append(float(data.close))
    def _entry_price(self, position, fallback):
        for attr in ("avg_px", "avg_price", "price"):
            value = getattr(position, attr, None)
            if value is not None:
                try: return float(value)
                except (TypeError, ValueError): pass
        return fallback
    def on_bar(self,bar):
        try: i=self.config.bar_types.index(bar.bar_type)
        except ValueError: return
        close=float(bar.close); self._bars[i].append(close); self._bar_index[i]+=1; os=self._orders(i)
        for o in os:
            if self._expires.get(o.client_order_id,10**18)<=self._bar_index[i]: self.cancel_order(o)
        p=self._position(i); sig=self._signal(i,close)
        if p is not None:
            iid=self.config.instrument_ids[i]
            if self.mode in ('bracket_trend','bracket_rsi','intraday_bracket') and not any('protection' in (o.tags or []) for o in os):
                entry=self._entry_price(p,close)
                tp=1.06 if self.mode=='bracket_trend' else (1.006 if self.mode=='intraday_bracket' else 1.04)
                sl=.97 if self.mode=='bracket_trend' else (.996 if self.mode=='intraday_bracket' else .98)
                self.submit_order(self.order_factory.limit(instrument_id=iid,order_side=OrderSide.SELL,quantity=p.quantity,price=self._instruments[i].make_price(entry*tp),reduce_only=True,tags=['protection','take_profit']))
                self.submit_order(self.order_factory.stop_market(instrument_id=iid,order_side=OrderSide.SELL,quantity=p.quantity,trigger_price=self._instruments[i].make_price(entry*sl),reduce_only=True,tags=['protection','stop_loss']))
            elif self.mode=='trail_limit' and not any('protection' in (o.tags or []) for o in os):
                self.submit_order(self.order_factory.trailing_stop_limit(instrument_id=iid,order_side=OrderSide.SELL,quantity=p.quantity,trailing_offset=self._instruments[i].make_price(close*.04),limit_offset=self._instruments[i].make_price(close*.005),trailing_offset_type=__import__('nautilus_trader.model.enums',fromlist=['TrailingOffsetType']).TrailingOffsetType.PRICE,reduce_only=True,tags=['protection']))
            elif self.mode in ('limit_rsi','limit_trend') and not any('take_profit' in (o.tags or []) for o in os):
                entry=self._entry_price(p,close); target=entry*(1.03 if self.mode=='limit_rsi' else 1.04)
                self.submit_order(self.order_factory.limit(instrument_id=iid,order_side=OrderSide.SELL,quantity=p.quantity,price=self._instruments[i].make_price(target),reduce_only=True,tags=['exit','take_profit']))
            if (self.mode in ('sma','signal_change','limit_trend') and sig==0) or (self.mode=='rsi' and sig is not None and sig>60):
                self.close_all_positions(iid,reduce_only=True)
            self._prev[i]=int(sig or 0); return
        if os or not self.portfolio.is_flat(self.config.instrument_ids[i]) or sig is None: return
        enter=(sig==1 and self._prev[i]==0) if self.mode in ('sma','signal_change') else ((sig==1) if self.mode in ('limit_trend','bracket_trend') else sig < (30 if self.mode=='intraday_bracket' else (40 if self.mode=='limit_rsi' else 35)))
        if not enter: self._prev[i]=int(sig or 0); return
        inst=self._instruments[i]; q=self._qty(i,close)
        if self.mode=='oco':
            self.submit_order(self.order_factory.limit(instrument_id=inst.id,order_side=OrderSide.BUY,quantity=q,price=inst.make_price(close*.98),tags=['entry']))
            self.submit_order(self.order_factory.stop_market(instrument_id=inst.id,order_side=OrderSide.BUY,quantity=q,trigger_price=inst.make_price(close*1.02),tags=['entry']))
        elif self.mode in ('limit_rsi','limit_trend'):
            o=self.order_factory.limit(instrument_id=inst.id,order_side=OrderSide.BUY,quantity=q,price=inst.make_price(close*(.985 if self.mode=='limit_rsi' else .99))); self._expires[o.client_order_id]=self._bar_index[i]+self.config.entry_ttl_bars; self.submit_order(o)
        else:
            o=self.order_factory.market(instrument_id=inst.id,order_side=OrderSide.BUY,quantity=q); self._expires[o.client_order_id]=self._bar_index[i]+self.config.entry_ttl_bars; self.submit_order(o)
        self._prev[i]=int(sig or 0)
    def on_stop(self):
        for iid,bt in zip(self.config.instrument_ids,self.config.bar_types): self.cancel_all_orders(iid); self.close_all_positions(iid,reduce_only=True); self.unsubscribe_bars(bt)
