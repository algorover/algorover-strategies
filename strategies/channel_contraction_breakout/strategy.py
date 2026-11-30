from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from collections import deque
from datetime import timedelta
from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

class ChannelContractionBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId; bar_type: BarType
    channel_bars: PositiveInt = 24; channel_width_pct: PositiveFloat = 0.01
    breakout_buffer_pct: PositiveFloat = 0.001; confirmation_bars: PositiveInt = 2
    hold_bars: PositiveInt = 24; warmup_days: PositiveInt = 3
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.8
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ChannelContractionBreakout(Strategy):
    """Documented CB2 rule: break a tight channel, confirm, then exit after a fixed hold."""
    def __init__(self, config: ChannelContractionBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None; self._bars: deque[Bar] = deque(maxlen=int(config.channel_bars)+1)
        self._long = self._short = self._held = 0
    def on_start(self) -> None:
        self.instrument=self.cache.instrument(self.config.instrument_id)
        if self.instrument is None: self.stop(); return
        self.request_bars(self.config.bar_type,start=self.clock.utc_now()-timedelta(days=self.config.warmup_days)); self.subscribe_bars(self.config.bar_type)
    def on_historical_data(self,data) -> None:
        if isinstance(data,Bar) and data.bar_type==self.config.bar_type:self._bars.append(data)
    def on_bar(self,bar:Bar)->None:
        if bar.bar_type!=self.config.bar_type or self.instrument is None or self._working():return
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(self.config.instrument_id):
            self._held+=1
            if self._held>=self.config.hold_bars:self.close_all_positions(self.config.instrument_id,reduce_only=True);self._held=0
            self._bars.append(bar);return
        if len(self._bars)>=self.config.channel_bars:
            prior=list(self._bars)[-int(self.config.channel_bars):]; hi=max(x.high.as_double() for x in prior); lo=min(x.low.as_double() for x in prior); close=bar.close.as_double()
            if lo and (hi-lo)/lo<=self.config.channel_width_pct:
                upper=lo*(1+self.config.channel_width_pct)*(1+self.config.breakout_buffer_pct); lower=hi*(1-self.config.channel_width_pct)*(1-self.config.breakout_buffer_pct)
                self._long=self._long+1 if close>upper else 0;self._short=self._short+1 if close<lower else 0
                if self._long>=self.config.confirmation_bars:self._enter(OrderSide.BUY,close);self._long=self._short=self._held=0
                elif self._short>=self.config.confirmation_bars:self._enter(OrderSide.SELL,close);self._long=self._short=self._held=0
            else:self._long=self._short=0
        self._bars.append(bar)
    def _working(self)->bool:return bool(self.cache.orders_open(instrument_id=self.config.instrument_id,strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id,strategy_id=self.id))
    def _enter(self, side: OrderSide, price: float) -> None:
        q = self._qty(price)
        if q is None or float(q) <= 0.0:
            return
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=q))

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="channel-contraction-breakout", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="channel-contraction-breakout", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._long = self._short = self._held = 0

        return True
