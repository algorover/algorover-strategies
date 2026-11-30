from __future__ import annotations

STRATEGY_SLUG = "tv-bb-breakout-cab9"
from collections import deque
from datetime import timedelta
from math import sqrt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

def crossed_over(pa, pb, a, b):
    return pa <= pb and a > b

def crossed_under(pa,pb,a,b):
    return pa>=pb and a<b
class TvBbBreakoutCab9Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId; bar_type: BarType
    bb_length: PositiveInt = 15; bb_mult: PositiveFloat = 2.0
    vol_length: PositiveInt = 15; vol_ma_length: PositiveInt = 15
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0; leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3; max_total_exposure_fraction: PositiveFloat = 0.36
    max_equivalent_leverage: PositiveFloat = 10.0
class TvBbBreakoutCab9(Strategy):
    def __init__(self, config):
        super().__init__(config); self.instrument=None; self.prices=deque(maxlen=config.bb_length); self.stdhist=deque(maxlen=config.vol_ma_length); self._pc=None; self._pu=None; self._pl=None
    def on_start(self):
        self.instrument=self.cache.instrument(self.config.instrument_id)
        self.request_bars(self.config.bar_type,start=self.clock.utc_now()-timedelta(days=self.config.warmup_days))
        self.subscribe_bars(self.config.bar_type)
    def on_bar(self, bar: Bar):
        if bar.bar_type!=self.config.bar_type or not self.instrument: return
        c=bar.close.as_double(); self.prices.append(c)
        if len(self.prices)<self.prices.maxlen: return
        mean=sum(self.prices)/len(self.prices); dev=sqrt(sum((x-mean)**2 for x in self.prices)/len(self.prices))
        upper=mean+self.config.bb_mult*dev; lower=mean-self.config.bb_mult*dev
        std=dev; self.stdhist.append(std)
        vol_ok=True
        if len(self.stdhist)==self.stdhist.maxlen:
            vol_ok=std>sum(self.stdhist)/len(self.stdhist)
        long_sig=self._pc is not None and crossed_over(self._pc,upper,c,upper)
        short_sig=self._pc is not None and crossed_under(self._pc,lower,c,lower)
        self._pc,self._pu,self._pl=c,upper,lower
        if long_sig and vol_ok:
            if self.portfolio.is_net_short(self.config.instrument_id): self.close_all_positions(self.config.instrument_id,reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id): self._open(c,OrderSide.BUY)
        elif short_sig and vol_ok:
            if self.portfolio.is_net_long(self.config.instrument_id): self.close_all_positions(self.config.instrument_id,reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id): self._open(c,OrderSide.SELL)
        elif short_sig and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id,reduce_only=True)
        elif long_sig and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id,reduce_only=True)

    def _open(self, price: float, side: OrderSide):
        if self.instrument is None: return
        try:
            snap=account_exposure_snapshot(self.portfolio,self.cache,[self.config.instrument_id],fallback_price=price)
            c=self.config
            d=capital_fraction_decision(initial_capital=c.initial_capital,leverage=c.leverage,order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snap.current_equity,current_gross_exposure=snap.current_gross_exposure,
                reserved_open_order_exposure=snap.reserved_open_order_exposure,price=price,contract_multiplier=float(self.instrument.multiplier))
            qty=round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda raw:self.instrument.make_qty(raw,round_down=True))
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
            self.submit_order(self.order_factory.market(self.config.instrument_id,side,qty))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=exc)
