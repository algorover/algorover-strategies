from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "css-lfu-v0-1"


class RollingCompositeMomentumReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsx_length: PositiveInt = 14
    qqe_length: PositiveInt = 14
    qqe_smooth: PositiveInt = 5
    qqe_factor: PositiveFloat = 4.236
    qqe_source: str = 'close'
    keltner_source: str = 'close'
    long_threshold: float = 1.0
    short_threshold: float = -1.0
    lookback: PositiveInt = 144
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 10000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class Ema:
    def __init__(self,n:int) -> None:
        self.alpha=2/(n+1)
        self.value=None

    def update(self,value:float) -> float:
        self.value=value if self.value is None else self.value+self.alpha*(value-self.value)
        return self.value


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


class Sma:
    def __init__(self, length: int) -> None:
        self.values = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if len(self.values) == self.values.maxlen:
            return sum(self.values) / len(self.values)
        return None
def price_source(bar, source: str) -> float:
    o,h,l,p=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
    return {"open":o,"high":h,"low":l,"close":p,"hl2":(h+l)/2,"hlc3":(h+l+p)/3,"ohlc4":(o+h+l+p)/4}[source]




class Rsx:
    def __init__(self,length: int) -> None:
        self.weight=3/(length+2)
        self.previous=None
        self.momentum=[0.0]*6
        self.absolute=[0.0]*6

    def _filter(self,states: list[float],value: float) -> float:
        # 三层双级平滑，各层保留各自上根的状态。
        for i in range(0,6,2):
            states[i]+=self.weight*(value-states[i])
            states[i+1]+=self.weight*(states[i]-states[i+1])
            value=1.5*states[i]-.5*states[i+1]
        return value

    def update(self,close: float) -> float | None:
        prior,self.previous=self.previous,close
        if prior is None:
            return None
        move=(close-prior)*100
        momentum=self._filter(self.momentum,move)
        magnitude=self._filter(self.absolute,abs(move))
        return min(max(50*(1+momentum/magnitude),0),100) if magnitude else None


class Qqe:
    def __init__(self,c) -> None:
        self.factor=c.qqe_factor
        self.movement,self.absolute,self.range=Wilder(c.qqe_length),Wilder(c.qqe_length),Wilder(c.qqe_length)
        self.smooth=Ema(c.qqe_smooth)
        self.price=self.previous_index=self.stop=None

    def update(self,value: float) -> tuple[float | None, float | None]:
        previous,self.price=self.price,value
        if previous is None:
            return None,self.stop
        movement=self.movement.update(value-previous)
        magnitude=self.absolute.update(abs(value-previous))
        if magnitude is None or magnitude==0:
            return None,self.stop
        index=50*self.smooth.update(movement/magnitude)+50
        prior,self.previous_index=self.previous_index,index
        variation=self.range.update(abs(index-prior)) if prior is not None else None
        if self.stop is None:
            self.stop=index
        elif prior is not None:
            if prior<=self.stop<index:
                self.stop=index-variation*self.factor if variation is not None else None
            elif prior>=self.stop>index:
                self.stop=index+variation*self.factor if variation is not None else None
        return index,self.stop


class Wave:
    def __init__(self) -> None:
        self.mean,self.channel,self.fast=Ema(10),Ema(10),Ema(3)
        self.slow=Sma(3)

    def update(self,value: float) -> float | None:
        center=self.mean.update(value)
        deviation=self.channel.update(abs(value-center))
        if deviation==0:
            return None
        fast=self.fast.update((value-center)/(.015*deviation))
        slow=self.slow.update(fast)
        return fast-slow if slow is not None else None


def cross_score(before: float | None, now: float | None) -> int:
    if before is None or now is None:
        return 0
    return 1 if before<=0<now else -1 if before>=0>now else 0


class Signal:
    def __init__(self,config) -> None:
        if config.short_threshold>=config.long_threshold:
            raise ValueError("Long and short scores must be mutually exclusive")
        self.config=config
        self.rsx,self.qqe,self.wave=Rsx(config.rsx_length),Qqe(config),Wave()
        self.mid,self.range=Ema(34),Ema(88)
        self.close=self.previous_rsx=self.previous_wave=None
        self.scores=deque(maxlen=config.lookback)

    def update(self,bar) -> int | None:
        c=self.config
        high,low,close=(value.as_double() for value in (bar.high,bar.low,bar.close))
        prior,self.close=self.close,close
        spread=high-low if prior is None else max(high-low,abs(high-prior),abs(low-prior))
        distance=1.5*self.range.update(spread)
        center=self.mid.update(price_source(bar,c.keltner_source))
        rsx=self.rsx.update(close)
        index,stop=self.qqe.update(price_source(bar,c.qqe_source))
        rsx_diff=rsx-stop if rsx is not None and stop is not None else None
        wave=self.wave.update((high+low+close)/3)
        rsi_score=0 if index is None or stop is None else (index>stop)-(index<stop)
        channel_score=1 if close<=center-distance else -1 if close>=center+distance else 0
        score=cross_score(self.previous_rsx,rsx_diff)+rsi_score+channel_score+cross_score(self.previous_wave,wave)
        self.previous_rsx,self.previous_wave=rsx_diff,wave
        self.scores.append(score)
        if len(self.scores)<self.scores.maxlen:
            return None
        total=sum(self.scores)
        return 1 if total>=c.long_threshold else -1 if total<=c.short_threshold else None


class RollingCompositeMomentumReversal(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: RollingCompositeMomentumReversalConfig) -> None:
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
