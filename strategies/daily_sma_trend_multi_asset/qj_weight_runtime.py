from __future__ import annotations
from collections import defaultdict, deque
from datetime import datetime, timezone
from math import log, sqrt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums
from nautilus_trader.model.data import Bar
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

class QJWeightRuntime(Strategy):
    mode = "sma"
    frequency = "D"
    def __init__(self, config):
        super().__init__(config)
        if len(config.instrument_ids) != len(config.bar_types) or not config.instrument_ids:
            raise ValueError("matching markets are required")
        self._bars=[deque(maxlen=320) for _ in config.instrument_ids]
        self._pending=defaultdict(dict); self._prices=[None]*len(config.instrument_ids)
        self._last_ts=-1; self._last_key=None; self._last_targets={}; self._pending_targets=None
        self._state=[False]*len(config.instrument_ids); self._equity_peak=None; self._breaker_until=None
    def on_start(self):
        for bt in self.config.bar_types:
            self.request_bars(bt,start=self.clock.utc_now()-__import__('datetime').timedelta(days=self.config.warmup_days)); self.subscribe_bars(bt)
    def on_historical_data(self,data):
        if isinstance(data,Bar): self._ingest(data,False)
    def on_bar(self,bar): self._ingest(bar,True)
    def _ingest(self,bar,evaluate):
        try:i=self.config.bar_types.index(bar.bar_type)
        except ValueError:return
        self._pending[int(bar.ts_event)][i]=float(bar.close); row=self._pending[int(bar.ts_event)]
        if len(row)!=len(self.config.bar_types) or int(bar.ts_event)<=self._last_ts:return
        self._pending.pop(int(bar.ts_event),None); self._last_ts=int(bar.ts_event)
        for j in range(len(self._bars)): self._bars[j].append(row[j]); self._prices[j]=row[j]
        if evaluate and self._ready():
            snap=account_exposure_snapshot(self.portfolio,self.cache,list(self.config.instrument_ids),fallback_price=self._prices[0])
            self._equity_peak=max(self._equity_peak or snap.current_equity,snap.current_equity)
            if self.mode=='circuit' and self._equity_peak and snap.current_equity <= self._equity_peak*.85:
                d=datetime.fromtimestamp(self._last_ts/1e9,timezone.utc); self._breaker_until=d.date()+__import__('datetime').timedelta(days=30)
            if self._period_changed(): self._rebalance()
    def _ready(self):
        need=252 if self.mode in {'dual_momentum','cross_momentum','cross_reversal','vol_momentum','te_gate'} else 200 if self.mode in {'sma','drift','defensive','circuit','vol_trend'} else 64 if self.mode in {'inverse_vol','risk_parity'} else 60 if self.mode in {'pairs_ratio','pairs_hedge'} else 26
        return all(len(x)>=need for x in self._bars)
    def _period_changed(self):
        d=datetime.fromtimestamp(self._last_ts/1e9,timezone.utc)
        if self.frequency=='D': key=d.date()
        elif self.frequency=='W': key=(d.isocalendar().year,d.isocalendar().week)
        elif self.frequency=='Q': key=(d.year,(d.month-1)//3)
        else: key=(d.year,d.month)
        if key==self._last_key:return False
        self._last_key=key; return True
    def _sma(self,x,n): return sum(list(x)[-n:])/n if len(x)>=n else None
    def _ema(self,x,n):
        if len(x)<n:return None
        v=x[0]; a=2/(n+1)
        for p in list(x)[1:]:v=a*p+(1-a)*v
        return v
    def _rsi(self,x):
        if len(x)<15:return None
        g=[max(x[i]-x[i-1],0) for i in range(-14,0)]; l=[max(x[i-1]-x[i],0) for i in range(-14,0)]
        al=sum(l)/14
        return 100 if al==0 else 100-100/(1+(sum(g)/14)/al)
    def _returns(self,n): return [x[-1]/x[-n]-1 for x in self._bars]
    def _weights(self):
        n=len(self._bars); w={}
        if self.mode=='circuit' and self._breaker_until is not None:
            d=datetime.fromtimestamp(self._last_ts/1e9,timezone.utc)
            if d.date() <= self._breaker_until:return {}
            self._breaker_until=None
        if self.mode in {'sma','drift','circuit'}:
            active=[i for i,x in enumerate(self._bars) if self._sma(x,50)>self._sma(x,200)]
            return {i:1/len(active) for i in active} if active else {}
        if self.mode=='rsi':
            for i,x in enumerate(self._bars):
                r=self._rsi(x)
                if r is not None and not self._state[i] and r<35:self._state[i]=True
                elif r is not None and self._state[i] and r>60:self._state[i]=False
                if self._state[i]:w[i]=1
            return {i:v/sum(w.values()) for i,v in w.items()} if w else {}
        if self.mode in {'dual_momentum','cross_momentum','cross_reversal','vol_momentum','te_gate'}:
            rs=self._returns(252); ranked=sorted(range(n),key=lambda i:rs[i],reverse=True)
            if self.mode=='dual_momentum': ranked=[i for i in ranked[:2] if rs[i]>0]
            elif self.mode in {'cross_momentum','cross_reversal'}:
                if self.mode=='cross_reversal': ranked=list(reversed(ranked))
                long=ranked[:min(3,n)]; short=ranked[-min(3,n):]
                return {**{i:1/len(long) for i in long},**{i:-1/len(short) for i in short}}
            elif self.mode=='te_gate': ranked=[i for i in ranked[:min(3,n)] if rs[i]>0]
            else: ranked=[i for i in ranked[:min(3,n)] if rs[i]>0]
            return {i:1/len(ranked) for i in ranked} if ranked else {}
        if self.mode in {'inverse_vol','risk_parity','vol_trend'}:
            vals=[]
            for i,x in enumerate(self._bars):
                if self.mode=='vol_trend' and not (self._sma(x,50)>self._sma(x,200)):continue
                rets=[x[j]/x[j-1]-1 for j in range(-63,0)]; vol=(sum((r-sum(rets)/len(rets))**2 for r in rets)/len(rets))**.5 if rets else 0
                if vol>0:vals.append((i,1/vol))
            z=sum(v for _,v in vals)
            if not z:return {}
            out={i:v/z for i,v in vals}
            if self.mode in {'vol_trend','vol_momentum'}:
                target=.10 if self.mode=='vol_trend' else .15
                port=sum((out[i]**2)*((sum((self._bars[i][j]/self._bars[i][j-1]-1)**2 for j in range(-63,0))/63)**.5)**2 for i in out)**.5
                scale=min(1.0,target/port) if port else 1.0; out={i:v*scale for i,v in out.items()}
            return out
        if self.mode=='defensive':
            gate=self._sma(self._bars[0],200); risk=[0,1,2,6,7]; defensive=[3,4,5]
            pool=risk if self._bars[0][-1]>gate else defensive; pool=[i for i in pool if i<n]
            return {i:1/len(pool) for i in pool} if pool else {}
        if self.mode in {'bollinger','macd'}:
            for i,x in enumerate(self._bars):
                if self.mode=='macd': ok=(self._ema(x,12) or 0)>(self._ema(x,26) or 0)
                else:
                    m=self._sma(x,20); sd=(sum((p-m)**2 for p in list(x)[-20:])/20)**.5 if m is not None else 0; ok=x[-1]<m-2*sd if m is not None else False
                if ok:w[i]=1
            return {i:v/sum(w.values()) for i,v in w.items()} if w else {}
        if self.mode in {'pairs_ratio','pairs_hedge'}:
            if n<2:return {}
            a=list(self._bars[0]); b=list(self._bars[1]); aa=a[-60:]; bb=b[-60:]
            if self.mode=='pairs_ratio': beta=1.0
            else:
                lx=[log(v) for v in aa]; ly=[log(v) for v in bb]; mx=sum(lx)/len(lx); my=sum(ly)/len(ly)
                den=sum((v-my)**2 for v in ly); beta=sum((x-mx)*(y-my) for x,y in zip(lx,ly))/den if den else 1.0
            spread=[log(x)-beta*log(y) for x,y in zip(aa,bb)]; m=sum(spread)/len(spread); sd=(sum((v-m)**2 for v in spread)/len(spread))**.5; z=(spread[-1]-m)/sd if sd else 0
            scale=1/(1+abs(beta))
            if z<-2:return {0:scale,1:-scale*beta}
            if z>2:return {0:-scale,1:scale*beta}
            return {}
        return {}
    def _rebalance(self):
        targets=self._weights()
        if self.mode=='te_gate' and self._last_targets:
            turnover=sum(abs(targets.get(i,0)-self._last_targets.get(i,0)) for i in set(targets)|set(self._last_targets))
            if turnover > .50: targets=self._last_targets
        if self.mode in {'drift','daily_partial_drift'} and self._last_targets:
            current={}
            for i in range(len(self.config.instrument_ids)):
                ps=self.cache.positions_open(instrument_id=self.config.instrument_ids[i],strategy_id=self.id)
                if ps: current[i]=float(ps[0].quantity)*self._prices[i]/max(1.0, self.config.initial_capital)
            if current and max(abs(targets.get(i,0)-current.get(i,0)) for i in set(targets)|set(current)) < .05:return
        if targets==self._last_targets and self._pending_targets is None:return
        if self._pending_targets is not None and all(self.portfolio.is_flat(i) for i in self.config.instrument_ids):
            targets=self._pending_targets; self._pending_targets=None
        elif any(not self.portfolio.is_flat(i) for i in self.config.instrument_ids):
            self._pending_targets=targets
            for i in self.config.instrument_ids:self.close_all_positions(i,reduce_only=True)
            return
        for i in self.config.instrument_ids:self.close_all_positions(i,reduce_only=True)
        for i,weight in targets.items():
            inst=self.cache.instrument(self.config.instrument_ids[i]); price=self._prices[i]
            if inst is None or price is None:continue
            snap=account_exposure_snapshot(self.portfolio,self.cache,list(self.config.instrument_ids),fallback_price=price)
            d=capital_fraction_decision(initial_capital=self.config.initial_capital,leverage=1.0,order_fraction=abs(float(weight)),max_total_exposure_fraction=self.config.max_total_exposure_fraction,max_equivalent_leverage=self.config.max_equivalent_leverage,current_equity=snap.current_equity,current_gross_exposure=snap.current_gross_exposure,reserved_open_order_exposure=snap.reserved_open_order_exposure,price=price,contract_multiplier=float(inst.multiplier))
            q=round_order_quantity(raw_quantity=d.raw_quantity,rounder=lambda x:inst.make_qty(x,round_down=True)); validate_order_minimums(quantity=float(q),price=price,contract_multiplier=float(inst.multiplier),min_quantity=float(inst.min_quantity) if inst.min_quantity else None,min_notional=float(inst.min_notional) if inst.min_notional else None)
            self.submit_order(self.order_factory.market(instrument_id=inst.id,order_side=OrderSide.BUY if weight>0 else OrderSide.SELL,quantity=q))
        self._last_targets=targets
    def on_stop(self):
        for iid,bt in zip(self.config.instrument_ids,self.config.bar_types):self.cancel_all_orders(iid);self.close_all_positions(iid,reduce_only=True);self.unsubscribe_bars(bt)
