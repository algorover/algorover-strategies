from __future__ import annotations

STRATEGY_SLUG = "monthly_continuous_futures_trend"
from collections import defaultdict, deque
from datetime import timedelta
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

class MonthlyContinuousFuturesTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_ids: tuple[InstrumentId, ...]
    bar_types: tuple[BarType, ...]
    warmup_days: PositiveInt = 400
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    rebalance_bars: PositiveInt = 1

class MonthlyContinuousFuturesTrend(Strategy):
    mode = "sma"
    def __init__(self, config: MonthlyContinuousFuturesTrendConfig):
        super().__init__(config)
        if len(config.instrument_ids) != len(config.bar_types) or not config.instrument_ids: raise ValueError("matching markets are required")
        self._bars = [deque(maxlen=220) for _ in config.instrument_ids]; self._pending = defaultdict(dict); self._prices = [None] * len(config.instrument_ids); self._last_ts = -1; self._last_targets = ()
    def on_start(self):
        for bt in self.config.bar_types:
            self.request_bars(bt, start=self.clock.utc_now()-timedelta(days=self.config.warmup_days)); self.subscribe_bars(bt)
    def on_historical_data(self, data):
        if isinstance(data, Bar): self._ingest(data, False)
    def on_bar(self, bar): self._ingest(bar, True)
    def _ingest(self, bar, evaluate):
        try: i=self.config.bar_types.index(bar.bar_type)
        except ValueError: return
        self._pending[int(bar.ts_event)][i]=float(bar.close)
        row=self._pending[int(bar.ts_event)]
        if len(row)!=len(self.config.bar_types) or bar.ts_event<=self._last_ts: return
        self._pending.pop(int(bar.ts_event),None); self._last_ts=int(bar.ts_event)
        for j in range(len(self._bars)): self._bars[j].append(row[j]); self._prices[j]=row[j]
        if evaluate and len(self._bars[0]) >= 50 and int(self._last_ts) % max(1,int(self.config.rebalance_bars)) == 0: self._rebalance()
    def _score(self, i):
        x=list(self._bars[i]); p=x[-1]
        if self.mode in ("sma","ema","macd","defensive"): return 1.0 if len(x)>=50 and p>sum(x[-50:])/50 else 0.0
        if self.mode in ("rsi","bollinger","pairs","reversal"): return 1.0 if len(x)>=20 and p<sum(x[-20:])/20 else 0.0
        return max(0.0, p/x[-20]-1.0) if len(x)>=20 and x[-20]>0 else 0.0
    def _rebalance(self):
        active=[i for i in range(len(self._bars)) if self._score(i)>0]
        if self.mode in ("pairs",): active=active[:2]
        targets=tuple(active)
        if targets==self._last_targets: return
        for iid in self.config.instrument_ids:
            self.close_all_positions(iid, reduce_only=True)
        if not targets: self._last_targets=(); return
        for i in targets:
            inst=self.cache.instrument(self.config.instrument_ids[i]); price=self._prices[i]
            if inst is None or price is None: continue
            snap=account_exposure_snapshot(self.portfolio,self.cache,[inst.id],fallback_price=price)
            d=capital_fraction_decision(initial_capital=self.config.initial_capital,leverage=1.0,order_fraction=float(self.config.order_fraction)/len(targets),max_total_exposure_fraction=self.config.max_total_exposure_fraction,max_equivalent_leverage=self.config.max_equivalent_leverage,current_equity=snap.current_equity,current_gross_exposure=snap.current_gross_exposure,reserved_open_order_exposure=snap.reserved_open_order_exposure,price=price,contract_multiplier=float(inst.multiplier))
            q=round_order_quantity(raw_quantity=d.raw_quantity,rounder=lambda x:inst.make_qty(x,round_down=True)); validate_order_minimums(quantity=float(q),price=price,contract_multiplier=float(inst.multiplier),min_quantity=float(inst.min_quantity) if inst.min_quantity else None,min_notional=float(inst.min_notional) if inst.min_notional else None)
            self.submit_order(self.order_factory.market(instrument_id=inst.id,order_side=OrderSide.BUY,quantity=q))
        self._last_targets=targets
    def on_stop(self):
        for iid,bt in zip(self.config.instrument_ids,self.config.bar_types): self.cancel_all_orders(iid); self.close_all_positions(iid,reduce_only=True); self.unsubscribe_bars(bt)
