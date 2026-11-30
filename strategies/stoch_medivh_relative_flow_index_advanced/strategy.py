from __future__ import annotations

from collections import deque
from math import floor
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, PositionId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-medivh-relative-flow-index-advanced"


class StochasticRelativeFlowBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 20
    mfi_period: PositiveInt = 16
    smooth: PositiveInt = 14
    stoch_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 1000000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.98
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.99


class Wilder:
    def __init__(self,n:int) -> None:
        self.seed=deque(maxlen=n)
        self.value=None

    def update(self,value:float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed)==self.seed.maxlen:
                self.value=sum(self.seed)/len(self.seed)
        else:
            self.value+=(value-self.value)/self.seed.maxlen
        return self.value




class Rsi:
    def __init__(self,period:int) -> None:
        self.gain,self.loss=Wilder(period),Wilder(period)
        self.previous=None

    def update(self,value:float) -> float | None:
        previous,self.previous=self.previous,value
        if previous is None:
            return None
        gain=self.gain.update(max(value-previous,0))
        loss=self.loss.update(max(previous-value,0))
        if gain is None or loss is None:
            return None
        return 100*gain/(gain+loss) if loss else 100.0

class AccumulatedSma:
    def __init__(self,n:int) -> None:
        self.values=deque(maxlen=n)
        self.total=None

    def update(self,value:float | None) -> float | None:
        old=self.values[0] if len(self.values)==self.values.maxlen else None
        self.values.append(value)
        self.total=(self.total or 0.0)-(old or 0.0)+value if value is not None else None
        return self.total/self.values.maxlen if self.total is not None else None


class Signal:
    def __init__(self,config) -> None:
        c=self.config=config
        self.rsi=Rsi(c.rsi_period)
        self.flow=deque(maxlen=c.mfi_period)
        self.combo=AccumulatedSma(c.smooth)
        self.direct=AccumulatedSma(c.smooth)
        self.highs,self.lows=deque(maxlen=c.stoch_period),deque(maxlen=c.stoch_period)
        self.stoch=deque(maxlen=3)
        self.atr=Wilder(7)
        self.close=self.typical=self.previous=None
        self.bracket={1:None,-1:None}
        self.prior=self.bracket.copy()
        self.exit_sides=set()

    def update(self,bar) -> int | None:
        h,l,p,v=(x.as_double() for x in (bar.high,bar.low,bar.close,bar.volume))
        old,self.close=self.close,p
        atr=self.atr.update(h-l if old is None else max(h-l,abs(h-old),abs(l-old)))
        rsi=self.rsi.update(p)
        typical=(h+l+p)/3
        before,self.typical=self.typical,typical
        if before is not None:
            self.flow.append((v*typical if typical>before else 0,v*typical if typical<before else 0))
        self.highs.append(h)
        self.lows.append(l)
        width=max(self.highs)-min(self.lows)
        if width>0:
            self.stoch.append(100*(p-min(self.lows))/width)
        k=sum(self.stoch)/3 if len(self.stoch)==3 else None
        direct,combined=None,None
        if len(self.flow)==self.flow.maxlen and rsi:
            gain=sum(x[0] for x in self.flow)
            loss=sum(x[1] for x in self.flow)
            mf=100*gain/(gain+loss) if gain+loss else None
            if mf is not None:
                uncapped=mf/rsi*(rsi+mf)/2
                direct=min(100,uncapped)
                inverse=100 if uncapped>100 else rsi/mf*(rsi+mf)/2 if mf else None
                if inverse is not None:
                    combined=min(100,(direct+inverse)/2)
        oscillator=self.combo.update(combined)
        line=self.direct.update(direct)
        line=min(line,100) if line is not None else None
        self.prior=self.bracket.copy()
        self.exit_sides=set()
        if k is not None and line is not None:
            if k>80 and line>80:
                self.exit_sides.add(1)
            if k<30 and line<30:
                self.exit_sides.add(-1)
        if k is not None and k<=10:
            self.exit_sides.add(-1)
        diff=k-min(oscillator,100) if k is not None and oscillator is not None else None
        previous,self.previous=self.previous,diff
        if (previous is not None and diff is not None and previous>=0>diff
                or k is not None and line is not None and k>=95 and line>85):
            self.bracket[-1]=(h+atr,p*0.85) if atr is not None else None
            return -1
        if (previous is not None and diff is not None and previous<=0<diff
                or k is not None and line is not None and k<=5 and line<15):
            self.bracket[1]=(l-atr,p*1.65) if atr is not None else None
            return 1
        return None

    def source_notional(self,equity:float,price:float) -> float:
        return floor(equity/price)*price

    def protection_hit(self,position,bar) -> bool:
        bracket=self.prior[1 if position.is_long else -1]
        if bracket is None:
            return False
        stop,take=bracket
        high,low=bar.high.as_double(),bar.low.as_double()
        return low<=stop or high>=take if position.is_long else high>=stop or low<=take


class StochasticRelativeFlowBracket(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: StochasticRelativeFlowBracketConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None or self.instrument.is_inverse:
            self.log.error(f"Linear instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def _signal(self, bar: Bar) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data)

    def _positions(self):
        return self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)

    def _working(self):
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return [order for order in (*orders, *inflight) if not order.is_closed]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        if bar.ts_event <= self._last_bar_ns:
            return
        target = self._signal(bar)
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        if target in (None, side) and side in self._signals.exit_sides:
            target = 0
        if target != self._rejected_target:
            self._rejected_target = None
        # 反手指令只在产生它的这根 K 线有效。
        self._deferred_entry = None
        # 显式全平信号与止损都持续到空仓，以保护尚在撤单中的部分成交。
        if position is not None and (self._stop_hit(position, bar) or target == 0):
            self._exit_latched = True

        orders = self._working()
        if self._opening is not None and not self._opening.is_closed:
            orders.append(self._opening)
        if orders:
            # 开仓市价单跨过一根完整 K 线仍未终结时尝试撤单，确认前继续计入预留。
            opening_orders = {order.client_order_id: order for order in orders if not order.is_reduce_only}
            for order in opening_orders.values():
                if not order.is_pending_cancel and order.client_order_id not in self._cancel_requested:
                    self._cancel_requested.add(order.client_order_id)
                    self.cancel_order(order)
            # 即使撤单尚未确认，也立即保护已成交的实际仓位；仅减仓单不重复提交。
            if self._exit_latched and position is not None and not any(order.is_reduce_only for order in orders):
                self.close_position(position, reduce_only=True)
            return
        self._cancel_requested.clear()
        if self._exit_latched:
            if position is not None:
                self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        if self._positions() or self._working() or self._exit_latched:
            return
        position_id, target, price = self._deferred_entry
        if event.position_id != position_id:
            return
        self._deferred_entry = None
        self._enter(target, price)

    def _stop_hit(self, position, bar: Bar) -> bool:
        # 保护按实际成交均价重建，进程重启后也可计算。
        if self._signals.protection_hit(position, bar):
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = self.config.stop_loss_pct
        if position.is_long:
            return bar.low.as_double() * 100 <= entry * (100 - pct)
        return bar.high.as_double() * 100 >= entry * (100 + pct)

    def _enter(self, target: int, price: float) -> None:
        if self._rejected_target == target:
            return
        quantity = self._qty(price)
        if quantity is None:
            self._rejected_target = target
            return
        self._opening_target = target
        self._opening = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(self._opening)

    def on_order_denied(self, event) -> None:
        if self._opening is not None and event.client_order_id == self._opening.client_order_id:
            self._rejected_target = self._opening_target

    def on_order_rejected(self, event) -> None:
        self.on_order_denied(event)

    def _qty(self, price: float):
        # 风控使用账户当前权益、实际持仓和未终结开仓订单的预留。
        instrument = self.instrument
        assert instrument is not None
        c = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [c.instrument_id], fallback_price=price,
            )
            multiplier = float(instrument.multiplier)
            sizing_base = snapshot.current_equity * c.leverage * c.order_fraction
            size_multiplier = self._signals.source_notional(snapshot.current_equity, price) / sizing_base if sizing_base > 0 else 1.0
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
                strategy_size_multiplier=size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(c.instrument_id), error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(c.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals = Signal(self.config)
        self._last_bar_ns = -1
        self._deferred_entry: tuple[PositionId, int, float] | None = None
        self._opening = None
        self._opening_target: int | None = None
        self._rejected_target: int | None = None
        self._cancel_requested = set()
        self._exit_latched = False
