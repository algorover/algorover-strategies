"""Native multi-instrument execution. Matching and commissions belong to the host.

Research-only candidate: native OHLC order chronology differs from the source
stop-first simulator. No synthetic fills, fabricated funding, or live certification.
"""
from dataclasses import dataclass, field
from datetime import timedelta
from math import floor, ceil, isfinite
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision,
    round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def entry_budget(equity, cap, fraction, account_equity, reserved, max_fraction):
    return max(0., min(max(0.,equity),cap)*fraction if account_equity*max_fraction-reserved >= min(max(0.,equity),cap)*fraction else account_equity*max_fraction-reserved)


def strategy_slug(family):
    return 'algorover-' + str(family).replace('_', '-') + '-portfolio'


def opening_decision(*, initial_capital, leverage, order_fraction, max_total_exposure_fraction,
                     max_equivalent_leverage, sleeve_cash, sleeve_cap, current_equity,
                     current_gross_exposure, reserved_open_order_exposure, price, contract_multiplier):
    """Sleeve budget through the shared current-equity decision.

    A sleeve cannot borrow another sleeve's initial allocation. The account cap
    uses the runtime snapshot; exposure is never an implicit zero.
    """
    budget = entry_budget(
        sleeve_cash, sleeve_cap, order_fraction, current_equity,
        current_gross_exposure + reserved_open_order_exposure, max_equivalent_leverage,
    )
    if budget <= 0:
        return None
    headroom = current_equity * max_equivalent_leverage - current_gross_exposure - reserved_open_order_exposure
    if budget > headroom:
        budget = headroom
    if budget <= 0:
        return None
    multiplier = budget / (current_equity * leverage * order_fraction)

    def decide(size_multiplier):
        return capital_fraction_decision(
            initial_capital=initial_capital, leverage=leverage, order_fraction=order_fraction,
            max_total_exposure_fraction=max_total_exposure_fraction,
            max_equivalent_leverage=max_equivalent_leverage, current_equity=current_equity,
            current_gross_exposure=current_gross_exposure,
            reserved_open_order_exposure=reserved_open_order_exposure,
            strategy_size_multiplier=size_multiplier, price=price, contract_multiplier=contract_multiplier,
        )

    try:
        return decide(multiplier)
    except OrderSizingError as error:
        if error.code != OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED:
            raise
        return decide(multiplier * (1 - 1e-9))


def protective_prices(price, atr, stop_atr, take_atr, tick, side):
    if not all(isfinite(x) and x>0 for x in (price,atr,stop_atr,take_atr,tick)) or side not in (-1,1):
        raise ValueError('Invalid protective risk inputs')
    stop=price-side*atr*stop_atr; take=price+side*atr*take_atr
    stop=(floor(stop/tick+1e-10) if side==1 else ceil(stop/tick-1e-10))*tick
    take=(ceil(take/tick-1e-10) if side==1 else floor(take/tick+1e-10))*tick
    if min(stop,take)<=0: raise ValueError('Nonpositive protective price')
    return round(stop,12),round(take,12)


def benign_entry_rejection(reason):
    s=str(reason).lower().replace('_','-')
    return ('post-only' in s or 'post only' in s) and any(x in s for x in ('taker','match','market'))


def validate_signal_config(family, params, trend_sma):
    """Reject unsupported windows before allocating bounded streaming state."""
    schemas={'dpo':{'n'},'bop':{'n'},'cmo':{'n','s'},'kst':{'r','s','signal'}}
    for name in ('dual_thrust','engulfing','pin_bar','exhaustion','heikin_ashi','cci_breakout'):
        schemas[name]={'n','k'}
    if family not in schemas or not isinstance(params,dict) or set(params)!=schemas[family]:
        raise ValueError('Unsupported signal family/parameters')
    if type(trend_sma) is not int or not 0<=trend_sma<=200:
        raise ValueError('trend_sma must be an integer in 0..200')
    def period(value):
        if type(value) is not int or not 1<=value<=255:
            raise ValueError('Signal periods must be integers in 1..255')
        return value
    if family=='kst':
        if any(not isinstance(params[key],(list,tuple)) or len(params[key])!=4 for key in ('r','s')):
            raise ValueError('KST requires four ROC and smoothing periods')
        warmup=max(period(r)+period(v) for r,v in zip(params['r'],params['s']))+period(params['signal'])
    else:
        warmup=period(params['n'])
        if family=='cmo':warmup+=period(params['s'])
        if 'k' in params:
            k=params['k']
            if type(k) not in (int,float) or not isfinite(k) or (k<0 if family in ('exhaustion','heikin_ashi') else k<=0):
                raise ValueError('Invalid signal threshold k')
    if warmup>=256:
        raise ValueError('Signal lookback exceeds streaming history')


class BaseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: list[InstrumentId]
    bar_types: list[BarType]
    family: str
    signal_parameters: dict
    trend_sma: int = 0
    execution_mode: str = 'market'
    bar_minutes: int = 60
    stop_atr: float = 2.
    take_atr: float = 5.
    max_hold: int = 48
    trading_start_ns: int = 0
    trading_end_ns: int = 0


@dataclass
class Sleeve:
    instrument_id: object
    bar_type: object
    stream: object
    cash: float
    cap: float
    instrument: object = None
    bars: int = 0
    last_ns: int = 0
    last_close: float = 0.
    entry_id: object = None
    stop_id: object = None
    take_id: object = None
    close_id: object = None
    entry_atr: float = 0.
    entry_bar: int = 0
    signed_qty: float = 0.
    average: float = 0.
    closing: bool = False
    fault: str = ''
    replacing: set = field(default_factory=set)
    flattening: bool = False
    sizing_block: int = 0


class BaseStrategy(Strategy):
    def __init__(self, config):
        super().__init__(config)
        from .signals import StreamingSignals
        n=len(config.instrument_ids)
        if n!=10 or len(set(config.instrument_ids))!=n or len(config.bar_types)!=n:
            raise ValueError('Exactly ten distinct sleeves required')
        if any(b.instrument_id!=i for i,b in zip(config.instrument_ids,config.bar_types)):
            raise ValueError('Instrument/bar mismatch')
        if config.bar_minutes not in (15,60) or any(b.spec.timedelta.total_seconds()!=config.bar_minutes*60 for b in config.bar_types):
            raise ValueError('Timeframe mismatch')
        if config.execution_mode not in ('maker','market'):
            raise ValueError('Unsupported entry mode')
        if not all(isfinite(x) and x>0 for x in (config.initial_capital,config.stop_atr,config.take_atr,config.order_fraction)):
            raise ValueError('Invalid capital/risk')
        if config.leverage!=1 or not 0<config.order_fraction<=1 or not 0<config.max_total_exposure_fraction<=1 or config.max_equivalent_leverage!=1:
            raise ValueError('Unlevered capped portfolio required')
        if type(config.max_hold) is not int or config.max_hold<1 or config.trading_start_ns<0 or (config.trading_end_ns and config.trading_end_ns<=config.trading_start_ns):
            raise ValueError('Invalid holding period/window')
        validate_signal_config(config.family,config.signal_parameters,config.trend_sma)
        trial=dict(family=config.family,params=config.signal_parameters,trend_sma=config.trend_sma)
        cap=config.initial_capital/n
        self.sleeves={i:Sleeve(i,b,StreamingSignals(trial),cap,cap) for i,b in zip(config.instrument_ids,config.bar_types)}
        self.order_sleeves={}
        self.audit={'entry_submissions':0,'protective_submissions':0,'fills':0,'fees':0.,'closed_positions':0,'faults':[], 'post_only_rejections':0,'max_entry_notional':0.,'funding_applied_by_strategy':False}

    def _positions(self,s):
        return [p for p in self.cache.positions_open(strategy_id=self.id) if p.instrument_id==s.instrument_id]

    def _orders(self,s):
        orders=self.cache.orders_open(strategy_id=self.id)+self.cache.orders_inflight(strategy_id=self.id)
        return list({o.client_order_id:o for o in orders if o.instrument_id==s.instrument_id}.values())

    def _active(self,oid):
        order=self.cache.order(oid) if oid else None
        return order if order and not order.is_closed else None

    def _cancel(self,s,oid):
        order=self._active(oid)
        if order and not order.is_pending_cancel:
            s.replacing.add(oid)
            self.cancel_order(order)

    def _send(self,s,order):
        self.order_sleeves[order.client_order_id]=s.instrument_id
        self.submit_order(order)

    def on_start(self):
        for s in self.sleeves.values():
            s.instrument=self.cache.instrument(s.instrument_id)
            if s.instrument is None:
                s.fault='Missing instrument';self.audit['faults'].append(str(s.instrument_id)+': '+s.fault)
                continue
            if self._positions(s) or self._orders(s): self._fail(s,'Untracked position/order on startup')
            self.subscribe_bars(s.bar_type)
        self.clock.set_timer('risk_guard',interval=timedelta(seconds=30),callback=self._guard)

    def _fail(self,s,reason):
        if not s.fault:
            s.fault=str(reason);self.audit['faults'].append(str(s.instrument_id)+': '+s.fault)
            self.log.error(s.fault)
        self._flatten(s)

    def _flatten(self,s):
        # Cancellation/submission can synchronously dispatch another callback.
        if s.flattening:return
        s.flattening=True
        try:
            s.closing=True
            for oid in (s.entry_id,s.stop_id,s.take_id):self._cancel(s,oid)
            # Include orphaned/older replacement orders discovered on startup.
            for order in self._orders(s):
                if order.client_order_id!=s.close_id:self._cancel(s,order.client_order_id)
            if self._active(s.close_id): return
            positions=self._positions(s)
            if not positions:
                if not self._orders(s):
                    s.entry_id=s.stop_id=s.take_id=s.close_id=None
                    s.closing=False
                return
            for p in positions:
                order=self.order_factory.market(instrument_id=s.instrument_id,order_side=OrderSide.SELL if p.is_long else OrderSide.BUY,quantity=p.quantity,reduce_only=True)
                s.close_id=order.client_order_id;self._send(s,order)
        finally:
            s.flattening=False

    def _guard(self,event):
        now=self.clock.timestamp_ns()
        for s in self.sleeves.values():
            if s.instrument is None:continue
            if s.fault or s.closing:self._flatten(s)
            elif s.last_ns and now-s.last_ns>self.config.bar_minutes*120_000_000_000 and (self._positions(s) or self._orders(s)):
                self._fail(s,'Stale bar feed with exposure')

    def _equity_and_reserved(self):
        equity=reserved=0.
        for s in self.sleeves.values():
            equity+=s.cash+s.signed_qty*(s.last_close-s.average)
            reserved+=abs(s.signed_qty)*s.last_close
            for order in self._orders(s):
                if not order.is_reduce_only:
                    px=float(order.price) if hasattr(order,'price') and order.price is not None else s.last_close
                    reserved+=float(order.leaves_qty)*px
        # The account may include funding or other positions: never allow the
        # strategy's ledger to enlarge the account's actual available margin.
        account=self.portfolio.account(self.config.instrument_ids[0].venue)
        if account is not None:
            from nautilus_trader.model.currencies import USDT
            available=account.balance_free(USDT)
            if available is not None: equity=min(equity,float(available)+reserved)
        return equity,reserved

    def on_bar(self,bar):
        s=self.sleeves.get(bar.bar_type.instrument_id)
        if s is None or bar.bar_type!=s.bar_type:return
        try:self._bar(s,bar)
        except Exception as exc:self._fail(s,'bar: '+str(exc))

    def _bar(self,s,bar):
        if bar.ts_event<=s.last_ns:raise ValueError('Nonmonotonic bar')
        row={k:float(getattr(bar,k)) for k in ('open','high','low','close','volume')}
        if not all(isfinite(x) for x in row.values()) or row['low']<=0 or row['volume']<0 or row['high']<max(row['open'],row['close']) or row['low']>min(row['open'],row['close']):raise ValueError('Invalid OHLCV')
        row['open_time_ms']=bar.ts_event//1_000_000-self.config.bar_minutes*60000
        flags,atr=s.stream.update(row)
        s.bars+=1;s.last_ns=bar.ts_event;s.last_close=row['close']
        if self.config.trading_end_ns and bar.ts_event>=self.config.trading_end_ns:
            self._flatten(s);return
        if s.fault or s.closing:self._flatten(s);return
        if self._active(s.entry_id):
            self._cancel(s,s.entry_id)  # completed next bar is the one-bar TTL
            return
        pos=self._positions(s)
        if pos:
            le,se,lx,sx=flags
            side=1 if pos[0].is_long else -1
            if s.bars-s.entry_bar>=self.config.max_hold or (lx or se if side==1 else sx or le):self._flatten(s)
            return
        if self._orders(s):
            for oid in (s.stop_id,s.take_id,s.close_id):self._cancel(s,oid)
            return
        if bar.ts_event<self.config.trading_start_ns or not isfinite(atr) or atr<=0:return
        le,se,_,_=flags
        if bool(le)==bool(se):
            s.sizing_block=0
            return
        side=1 if le else -1
        price=s.last_close
        tick=float(s.instrument.price_increment)
        if self.config.execution_mode=='maker':
            raw=price*(1-side*.0002)
            price=(floor(raw/tick) if side==1 else ceil(raw/tick))*tick
        self._open(s,side,price,atr)

    def _open(self,s,side,price,atr):
        if s.sizing_block not in (0,side):
            s.sizing_block=0
        if s.sizing_block==side:
            return
        slug=strategy_slug(self.config.family)
        identity=dict(instrument_id=str(s.instrument_id))
        try:
            snapshot=account_exposure_snapshot(self.portfolio,self.cache,self.config.instrument_ids,fallback_price=price)
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=slug,error=error,**identity)
            return
        try:
            decision=opening_decision(
                initial_capital=self.config.initial_capital,leverage=self.config.leverage,
                order_fraction=self.config.order_fraction,
                max_total_exposure_fraction=self.config.max_total_exposure_fraction,
                max_equivalent_leverage=self.config.max_equivalent_leverage,
                sleeve_cash=s.cash,sleeve_cap=s.cap,current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,contract_multiplier=float(s.instrument.multiplier),
            )
            if decision is None:
                return
            quantity=round_order_quantity(raw_quantity=decision.raw_quantity,rounder=lambda raw:s.instrument.make_qty(raw,round_down=True))
            if s.instrument.max_quantity is not None and quantity>s.instrument.max_quantity:
                quantity=s.instrument.max_quantity
            minimums=validate_order_minimums(
                quantity=float(quantity),price=price,contract_multiplier=float(s.instrument.multiplier),
                min_quantity=None if s.instrument.min_quantity is None else float(s.instrument.min_quantity),
                min_notional=None if s.instrument.min_notional is None else float(s.instrument.min_notional),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=slug,error=error,**identity)
            if error.code in (OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,OrderSizingErrorCode.BELOW_MINIMUM,OrderSizingErrorCode.INVALID_QUANTITY):
                s.sizing_block=side
            return
        emit_order_sizing_approved(strategy_slug=slug,context={
            'target_notional':decision.target_notional,'current_equity':snapshot.current_equity,
            'current_gross_exposure':snapshot.current_gross_exposure,
            'reserved_open_order_exposure':snapshot.reserved_open_order_exposure,
            'maximum_notional':decision.maximum_notional,'actual_notional':minimums.actual_notional,
            'quantity':float(quantity),
        },**identity)
        s.sizing_block=0
        kwargs=dict(instrument_id=s.instrument_id,order_side=OrderSide.BUY if side==1 else OrderSide.SELL,quantity=quantity)
        order=self.order_factory.limit(**kwargs,price=s.instrument.make_price(price),post_only=True) if self.config.execution_mode=='maker' else self.order_factory.market(**kwargs)
        s.entry_atr=atr;s.entry_bar=s.bars;s.entry_id=order.client_order_id
        self.audit['entry_submissions']+=1
        self.audit['max_entry_notional']=max(self.audit['max_entry_notional'],float(quantity)*price)
        self._send(s,order)

    def _protect(self,s):
        positions=self._positions(s)
        if len(positions)!=1:raise ValueError('Opening fill without unique position')
        p=positions[0];side=1 if p.is_long else -1
        self._cancel(s,s.entry_id)
        for oid in (s.stop_id,s.take_id):self._cancel(s,oid)
        if s.fault or s.closing:return
        stop,take=protective_prices(float(p.avg_px_open),s.entry_atr,self.config.stop_atr,self.config.take_atr,float(s.instrument.price_increment),side)
        kwargs=dict(instrument_id=s.instrument_id,order_side=OrderSide.SELL if side==1 else OrderSide.BUY,quantity=p.quantity,reduce_only=True)
        stop_order=self.order_factory.stop_market(**kwargs,trigger_price=s.instrument.make_price(stop))
        take_order=self.order_factory.market_if_touched(**kwargs,trigger_price=s.instrument.make_price(take))
        s.stop_id=stop_order.client_order_id;s.take_id=take_order.client_order_id
        s.entry_bar=s.bars
        self._send(s,stop_order)
        if not s.fault and not s.closing:
            self._send(s,take_order);self.audit['protective_submissions']+=1

    def on_order_filled(self,event):
        s=self.sleeves.get(self.order_sleeves.get(event.client_order_id))
        if s is None or event.instrument_id!=s.instrument_id:return
        try:
            qty=float(event.last_qty);px=float(event.last_px)
            signed=qty if event.order_side==OrderSide.BUY else -qty
            fee=float(event.commission)
            s.cash-=fee;self.audit['fees']+=fee;self.audit['fills']+=1
            old=s.signed_qty
            if old*signed>=0:
                s.average=(abs(old)*s.average+qty*px)/(abs(old)+qty)
            else:
                close=min(abs(old),qty);s.cash+=close*(px-s.average)*(1 if old>0 else -1)
                if qty>abs(old)+1e-9:raise ValueError('Reduce-only fill reversed exposure')
            s.signed_qty=old+signed
            if abs(s.signed_qty)<1e-10:s.signed_qty=0.;s.average=0.
            if event.client_order_id==s.entry_id:
                if s.fault or s.closing:self._flatten(s)
                else:self._protect(s)
            else:
                self._flatten(s)
        except Exception as exc:self._fail(s,'fill: '+str(exc))

    def on_position_closed(self,event):
        self.audit['closed_positions']+=1

    def on_order_rejected(self,event):
        s=self.sleeves.get(self.order_sleeves.get(event.client_order_id))
        if s is None:return
        if event.client_order_id==s.entry_id and benign_entry_rejection(event.reason):
            self.audit['post_only_rejections']+=1
            return
        order=self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            if not self._positions(s):return
            # Rejected conditional orders must never permanently lock new trading.
            # Flatten this position, then resume once all orders reconcile.
            self.audit['protective_rejections']=self.audit.get('protective_rejections',0)+1
            if event.client_order_id==s.close_id:
                if not s.fault:self.audit['faults'].append(str(s.instrument_id)+': close rejected')
                s.fault='close rejected';s.closing=True;return
            self._flatten(s);return
        self._fail(s,'order rejected: '+str(event.reason))

    def on_order_denied(self,event):self.on_order_rejected(event)

    def on_order_canceled(self,event):
        s=self.sleeves.get(self.order_sleeves.get(event.client_order_id))
        if s is None:return
        if event.client_order_id in s.replacing:
            s.replacing.discard(event.client_order_id);return
        if event.client_order_id in (s.stop_id,s.take_id) and self._positions(s) and not s.closing:self._fail(s,'Unexpected protective cancellation')

    def on_order_expired(self,event):self.on_order_canceled(event)

    def on_order_cancel_rejected(self,event):
        s=self.sleeves.get(self.order_sleeves.get(event.client_order_id))
        if s is not None and self._active(event.client_order_id):
            self._fail(s,'Unresolved cancellation rejection')

    def on_stop(self):
        self.clock.cancel_timers()
        for s in self.sleeves.values():
            if s.instrument is not None:
                self._flatten(s);self.unsubscribe_bars(s.bar_type)
