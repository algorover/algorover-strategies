# SPDX-License-Identifier: MPL-2.0
# © blackcat1402
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

from collections import deque
import json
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


STRATEGY_SLUG = "l2-fibonacci-bands"


class OuterFibonacciRangeReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 233
    ma_kind: str = 'WMA'
    source: str = 'hl2'
    fib_multiple: PositiveFloat = 4.236
    range_length: PositiveInt = 89
    range_multiple: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    long_min_rsi: PositiveFloat = 60.0
    short_max_rsi: PositiveFloat = 40.0
    cooldown_bars: int = 3
    enable_long: bool = True
    enable_short: bool = True
    atr_length: PositiveInt = 14
    stop_multiple: PositiveFloat = 2.0
    take_multiple: PositiveFloat = 3.0
    enable_protection: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000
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




class Wma:
    def __init__(self,n:int) -> None:
        self.values=deque(maxlen=n)

    def update(self,value:float) -> float | None:
        self.values.append(value)
        if len(self.values)!=self.values.maxlen:
            return None
        return 2*sum(i*v for i,v in enumerate(self.values,1))/(len(self.values)*(len(self.values)+1))


class MovingAverage:
    def __init__(self,length:int,kind:str) -> None:
        if kind not in {"SMA","EMA","HMA","WMA"}:
            raise ValueError("Unsupported average kind")
        self.kind=kind
        self.average={"SMA":Sma,"EMA":Ema,"HMA":Wma,"WMA":Wma}[kind](length)
        self.half=Wma(max(length//2,1)) if kind=="HMA" else None
        self.root=Wma(int(length**.5+.5)) if kind=="HMA" else None

    def update(self,price:float) -> float | None:
        value=self.average.update(price)
        if self.half is None:
            return value
        partial=self.half.update(price)
        return self.root.update(2*partial-value) if partial is not None and value is not None else None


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


class Signal:
    def __init__(self,config) -> None:
        self.config=config
        self.ma=MovingAverage(config.ma_length,config.ma_kind)
        self.rsi=Rsi(config.rsi_length)
        self.atr=Wilder(config.atr_length)
        self.kc=Sma(config.range_length)
        self.prev_close=None
        self.previous=None
        self.index=0
        self.cooldown_until=0
        self.source_state=0
        self.side=0
        self.levels=None
        self.armed=None
        self.prior_armed=None
        self.exit_sides=()

    def observe_position(self,side) -> None:
        self.side=side

    def update(self,bar,historical=False) -> int | None:
        c=self.config
        high,low,close=(v.as_double() for v in (bar.high,bar.low,bar.close))
        src=price_source(bar,c.source)
        tr=high-low
        if self.prev_close is not None:
            tr=max(tr,abs(high-self.prev_close),abs(low-self.prev_close))
        atr=self.atr.update(tr)
        span=self.kc.update(tr if self.prev_close is not None else None)
        self.prev_close=close
        average=self.ma.update(src)
        rsi=self.rsi.update(src)
        distance=c.fib_multiple*c.range_multiple*span if span is not None else None
        gaps=None if average is None or distance is None else (src-average-distance,src-average+distance,src-average)
        previous,self.previous=self.previous,gaps
        if historical:
            return None
        self.index+=1
        self.exit_sides=()
        self.prior_armed=self.armed
        if self.side==0:
            self.source_state=0
        if gaps is None or previous is None or rsi is None:
            return None
        # 尽管原注释写退出优先，原布尔门在同根优先保留反向入场。
        direction=0
        if self.index>self.cooldown_until:
            if c.enable_long and self.source_state<=0 and previous[0]<=0<gaps[0] and rsi>c.long_min_rsi:
                direction=1
            if c.enable_short and self.source_state>=0 and previous[1]>=0>gaps[1] and rsi<c.short_max_rsi:
                direction=-1
        if direction:
            self.source_state=direction
            self.levels=None if atr is None else (
                close-direction*c.stop_multiple*atr,close+direction*c.take_multiple*atr
            )
        elif (self.source_state==1 and previous[2]>=0>gaps[2]
                or self.source_state==-1 and previous[2]<=0<gaps[2]):
            self.exit_sides=(self.source_state,)
            self.source_state=0
        if direction or self.exit_sides:
            self.cooldown_until=self.index+c.cooldown_bars
        if self.source_state==0 and self.side==0:
            self.levels=None
        self.armed=(self.side,self.levels) if c.enable_protection and self.side and self.levels else None
        return direction or None

    def protection_hit(self,position,bar) -> bool:
        prior=self.prior_armed
        side=1 if position.is_long else -1
        if prior is None or prior[0]!=side:
            return False
        stop,take=prior[1]
        h,l=bar.high.as_double(),bar.low.as_double()
        return l<=stop or h>=take if side>0 else h>=stop or l<=take

    def save(self) -> dict[str,bytes]:
        return {"state":json.dumps((self.source_state,self.cooldown_until-self.index,self.levels,self.armed)).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        self.source_state,self.cooldown_until,self.levels,self.armed=json.loads(state.get("state",b"[0,0,null,null]"))
        self.index=0


class OuterFibonacciRangeReversal(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: OuterFibonacciRangeReversalConfig) -> None:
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

    def _signal(self, bar: Bar, historical: bool = False) -> int | None:
        # 历史回补与实时订阅重叠时，每根收盘 K 线只推进一次。
        if bar.ts_event <= self._last_bar_ns:
            return None
        self._last_bar_ns = bar.ts_event
        return self._signals.update(bar, historical=historical)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._signal(data, historical=True)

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
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        self._signals.observe_position(side)
        target = self._signal(bar)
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

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)
