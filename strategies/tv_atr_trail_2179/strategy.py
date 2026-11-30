from __future__ import annotations

STRATEGY_SLUG = "tv-atr-trail-2179"
from datetime import timedelta
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

class _Rma:
    def __init__(self,n):
        self.n=n; self.v=None; self.seed=[]
    def upd(self,x):
        if self.v is None:
            self.seed.append(x)
            if len(self.seed)<self.n: return None
            self.v=sum(self.seed)/self.n; return self.v
        self.v=(self.v*(self.n-1)+x)/self.n; return self.v

class _Trail:
    def __init__(self,period,mult):
        self.atr=_Rma(period); self.k=mult; self.v=None; self.pc=None; self.ps=None
    def upd(self,h,l,c):
        tr=h-l
        if self.pc is not None: tr=max(tr,abs(h-self.pc),abs(l-self.pc))
        self.pc=c
        atr=self.atr.upd(tr)
        if atr is None: self.ps=c; return
        nl=self.k*atr; p=0.0 if self.v is None else self.v; ps=c if self.ps is None else self.ps
        if c>p and ps>p: self.v=max(p,c-nl)
        elif c<p and ps<p: self.v=min(p,c+nl)
        elif c>p: self.v=c-nl
        else: self.v=c+nl
        self.ps=c

class TvAtrTrail2179Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 5
    atr_mult: PositiveFloat = 3.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0

class TvAtrTrail2179(Strategy):
    def __init__(self, config):
        super().__init__(config); self.instrument=None; self.tr=_Trail(config.atr_period,float(config.atr_mult))
    def on_start(self):
        self.instrument=self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type, start=self.clock.utc_now()-timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)
    def on_bar(self, bar: Bar):
        if bar.bar_type!=self.config.bar_type or not self.instrument: return
        h,l,c=bar.high.as_double(),bar.low.as_double(),bar.close.as_double()
        self.tr.upd(h,l,c)
        if self.tr.v is None: return
        buy=c>self.tr.v; sell=c<self.tr.v
        if buy and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id): self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.BUY)
        elif sell and not self.portfolio.is_net_short(self.config.instrument_id):
            if self.portfolio.is_net_long(self.config.instrument_id): self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(c, OrderSide.SELL)

    def _open(self, price: float, side: OrderSide):
        if self.instrument is None: return
        try:
            snap = account_exposure_snapshot(self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price)
            c=self.config
            d=capital_fraction_decision(initial_capital=c.initial_capital, leverage=c.leverage, order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction, max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity, current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure, price=price, contract_multiplier=float(self.instrument.multiplier))
            qty=round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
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

    def _flat_or_close(self):
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return False
        return True
