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
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, OrderSizingErrorCode, capital_fraction_decision, round_order_quantity,
    validate_order_minimums)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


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
    if family not in ('ar1_forecast', 'autocorrelation_switch', 'pvt_signal', 'volume_climax_failure', 'volume_price_correlation', 'prior_day_range_failure', 'session_open_failure', 'drawdown_recovery') or params not in ({'n':16},{'n':32}) or trend_sma not in (0,200):raise ValueError('Unsupported frozen A signal')



STRATEGY_SLUG = "research100-ar1-forecast"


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
    entry_sessions: list[str]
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


class BaseStrategy(Strategy):

    def _sizing_signal(self, instrument_id, long_entry, short_entry):
        locks = getattr(self, '_sizing_locks', None)
        if locks is None:
            self._sizing_locks = {}
            locks = self._sizing_locks
        signal = 1 if long_entry and not short_entry else -1 if short_entry and not long_entry else 0
        key = str(instrument_id)
        if locks.get(key) != signal:
            locks.pop(key, None)

    def _open(self, instrument, sleeve_cash, sleeve_cap, fraction, side, price, timestamp_ns):
        """Size one opening order through the shared managed-sizing contract.

        Returns the rounded quantity, or None when the order must not be sent.
        The cap is measured on current equity and counts open positions and
        reserved opening orders; a deterministic rejection locks the same side
        until the signal changes.
        """
        key = str(instrument.id)
        if getattr(self, '_sizing_locks', None) is None:
            self._sizing_locks = {}
        if self._sizing_locks.get(key) == side:
            self.audit['sizing_locked_skips'] = self.audit.get('sizing_locked_skips', 0) + 1
            return None
        record = dict(timestamp_ns=int(timestamp_ns), instrument_id=key, side=side,
                      accepted=False, sleeve_cash=float(sleeve_cash) if sleeve_cash is not None else None,
                      sleeve_cap=float(sleeve_cap), fraction=float(fraction), price=float(price))
        try:
            ids = list(getattr(self.config, 'instrument_ids', ()))
            if not ids:
                ids = [self.config.instrument_id]
            ids = list(dict.fromkeys(ids + [p.instrument_id for p in self.cache.positions_open()]))
            snapshot = account_exposure_snapshot(self.portfolio, self.cache, ids, fallback_price=price)
            record.update(current_equity=snapshot.current_equity,
                          gross_exposure=snapshot.current_gross_exposure,
                          reserved_exposure=snapshot.reserved_open_order_exposure)
            if not isfinite(snapshot.current_equity) or snapshot.current_equity <= 0:
                raise OrderSizingError(OrderSizingErrorCode.INVALID_CAPITAL, 'Nonpositive current equity')
            cash = snapshot.current_equity if sleeve_cash is None else float(sleeve_cash)
            cap = min(cash, float(sleeve_cap))
            if not isfinite(cap) or cap <= 0:
                raise OrderSizingError(OrderSizingErrorCode.INVALID_CAPITAL, 'Nonpositive sleeve budget')
            leverage = float(self.config.leverage)
            envelope = float(self.config.max_total_exposure_fraction)
            public_cap = leverage if self.config.max_equivalent_leverage is None else float(self.config.max_equivalent_leverage)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=leverage,
                order_fraction=fraction,
                strategy_size_multiplier=min(1.0, cap / snapshot.current_equity),
                current_equity=snapshot.current_equity,
                max_total_exposure_fraction=envelope,
                max_equivalent_leverage=min(public_cap, leverage * envelope),
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(instrument.multiplier))

            def round_quantity(raw):
                quantity = instrument.make_qty(raw, round_down=True)
                if instrument.max_quantity is not None and quantity > instrument.max_quantity:
                    quantity = instrument.max_quantity
                return quantity

            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=round_quantity)
            minimum = validate_order_minimums(
                quantity=float(quantity), price=price, contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None)
            if minimum.actual_notional > cap * fraction * leverage + 1e-7:
                raise OrderSizingError(OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                                       'Rounded order exceeds the sleeve budget')
            record.update(accepted=True, code='ACCEPTED', target_notional=decision.target_notional,
                          actual_notional=minimum.actual_notional, quantity=float(quantity),
                          maximum_notional=decision.maximum_notional)
            emit_order_sizing_approved(
                strategy_slug=STRATEGY_SLUG, instrument_id=key,
                context=dict(side=side, target_notional=decision.target_notional,
                             actual_notional=minimum.actual_notional, quantity=float(quantity),
                             maximum_notional=decision.maximum_notional,
                             current_equity=snapshot.current_equity,
                             current_gross_exposure=snapshot.current_gross_exposure,
                             reserved_open_order_exposure=snapshot.reserved_open_order_exposure))
            return quantity
        except OrderSizingError as exc:
            self._sizing_locks[key] = side
            record.update(code=str(exc.code.value), reason=str(exc))
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, error=exc, instrument_id=key,
                                        context=dict(side=side))
            return None
        finally:
            self.audit.setdefault('sizing_events', []).append(record)

    def __init__(self, config):
        super().__init__(config)
        from .signals import StreamingSignals
        n=len(config.instrument_ids)
        if n!=3 or len(set(config.instrument_ids))!=n or len(config.bar_types)!=n:
            raise ValueError('Exactly three distinct sleeves required')
        if any(b.instrument_id!=i for i,b in zip(config.instrument_ids,config.bar_types)):
            raise ValueError('Instrument/bar mismatch')
        if config.bar_minutes not in (15,60) or any(b.spec.timedelta.total_seconds()!=config.bar_minutes*60 for b in config.bar_types):
            raise ValueError('Timeframe mismatch')
        if config.execution_mode not in ('maker','market'):
            raise ValueError('Unsupported entry mode')
        if not all(isfinite(x) and x>0 for x in (config.initial_capital,config.stop_atr,config.take_atr,config.order_fraction)):
            raise ValueError('Invalid capital/risk')
        if config.leverage!=1 or not 0<config.order_fraction<=1 or not 0<config.max_total_exposure_fraction<=1 or config.max_equivalent_leverage is None or not 0<config.max_equivalent_leverage<=1:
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
        self._sizing_signal(s.instrument_id, flags[0], flags[1])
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
        if bool(le)==bool(se):return
        side=1 if le else -1
        if f"{bar.ts_event//(4*3600*10**9)%6}|{side}" not in self.config.entry_sessions:return
        price=s.last_close
        tick=float(s.instrument.price_increment)
        if self.config.execution_mode=='maker':
            raw=price*(1-side*.0002)
            price=(floor(raw/tick) if side==1 else ceil(raw/tick))*tick
        quantity=self._open(s.instrument, s.cash, s.cap, self.config.order_fraction, side, price, bar.ts_event)
        if quantity is None:return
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
