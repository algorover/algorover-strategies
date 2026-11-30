# SPDX-License-Identifier: MPL-2.0
# © mikul_se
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


STRATEGY_SLUG = "mikul-s-ichimoku-cloud-strategy-v-2-0"


class DualCloudLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_length: PositiveInt = 9
    base_length: PositiveInt = 26
    span_b_length: PositiveInt = 52
    displacement: PositiveInt = 26
    delta: PositiveInt = 26
    use_ma_filter: bool = False
    filter_kind: str = 'EMA'
    filter_length: PositiveInt = 200
    trail_source: str = 'Lows/Highs'
    trail_method: str = 'ATR'
    trail_pct: PositiveFloat = 10.0
    swing_length: PositiveInt = 7
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 1.0
    add_ichi_exit: bool = False
    use_take: bool = False
    take_pct: PositiveFloat = 25.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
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


class Sma:
    def __init__(self, length: int) -> None:
        self.values = deque(maxlen=length)

    def update(self, value: float | None) -> float | None:
        if value is not None:
            self.values.append(value)
        if len(self.values) == self.values.maxlen:
            return sum(self.values) / len(self.values)
        return None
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
        if kind not in {"SMA","EMA","HMA","VWMA","WMA"}:
            raise ValueError("Unsupported average kind")
        self.kind=kind
        self.average={"SMA":Sma,"EMA":Ema,"HMA":Wma,"VWMA":Sma,"WMA":Wma}[kind](length)
        self.weight=Sma(length) if kind=="VWMA" else None
        self.half=Wma(max(length//2,1)) if kind=="HMA" else None
        self.root=Wma(int(length**.5+.5)) if kind=="HMA" else None

    def update(self,price:float,volume:float) -> float | None:
        if self.weight is not None:
            weighted=self.average.update(price*volume)
            weights=self.weight.update(volume)
            return weighted/weights if weighted is not None and weights else None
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


class Atr:
    def __init__(self, n: int) -> None:
        self.average = Wilder(n)
        self.close = None

    def update(self, bar) -> float | None:
        high, low, close = (v.as_double() for v in (bar.high, bar.low, bar.close))
        previous, self.close = self.close, close
        tr = high - low if previous is None else max(high - low, abs(high - previous), abs(low - previous))
        return self.average.update(tr)




class Signal:
    def __init__(self,config) -> None:
        self.config=config
        if config.trail_method not in {"ATR","Percent","Ichi exit"} or config.trail_source not in {"Lows/Highs","Open","Close"}:
            raise ValueError("Unsupported source exit mode")
        self.ranges=deque(maxlen=max(config.conversion_length,config.base_length,config.span_b_length,config.swing_length))
        self.history=deque(maxlen=max(2*config.displacement+1,config.delta+1))
        self.atr=Atr(config.atr_length)
        self.ma=MovingAverage(config.filter_length,config.filter_kind) if config.filter_kind!="VWAP" else None
        self.vwap_day=None
        self.vwap_amount=self.vwap_weight=0.0
        self.previous=None
        self.side=0
        self.position=None
        self.stop=self.prior_stop=None
        self.limit=self.prior_limit=None
        self.exit_sides=()

    def observe_position(self,side,position) -> None:
        self.side,self.position=side,position

    def update(self,bar,historical=False) -> int | None:
        c=self.config
        o,h,l,p=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
        self.ranges.append((h,l))
        values=list(self.ranges)
        lines=[]
        for n in (c.conversion_length,c.base_length,c.span_b_length):
            items=values[-n:]
            lines.append((max(x for x,_ in items)+min(y for _,y in items))/2)
        fast,slow,b=lines
        a=(fast+slow)/2
        typical=(h+l+p)/3
        volume=bar.volume.as_double()
        self.history.append((a,b,h,p,typical))
        data=list(self.history)
        atr=self.atr.update(bar)
        if self.ma is not None:
            ma=self.ma.update(p,volume)
        else:
            day=(bar.ts_event-1)//86_400_000_000_000
            if day!=self.vwap_day:
                self.vwap_day=day
                self.vwap_amount=self.vwap_weight=0.0
            self.vwap_amount+=typical*volume
            self.vwap_weight+=volume
            ma=self.vwap_amount/self.vwap_weight if self.vwap_weight else None

        d=c.displacement
        cloud=max(data[-d][:2]) if len(data)>=d else None
        k=2*d-1
        delayed_cloud=max(data[-1-k][:2]) if len(data)>k else None
        delayed_high=data[-1-d][2] if len(data)>d else None
        lagged_price=data[-1-d][3] if len(data)>d else None
        past_typical=data[-1-c.delta][4] if len(data)>c.delta else None
        previous,self.previous=self.previous,(p,fast-slow,a-b,cloud,delayed_cloud,delayed_high,past_typical)
        self.exit_sides=()
        if historical:
            return None
        self.prior_stop,self.prior_limit=self.stop,self.limit
        if self.position is not None:
            entry=float(self.position.avg_px_open)
            self.limit=entry*(1+c.take_pct/100) if c.use_take else None
            anchor={"Open":o,"Close":p,"Lows/Highs":min(low for _,low in values[-c.swing_length:])}[c.trail_source]
            candidate=None
            if c.trail_method=="ATR" and atr is not None:
                candidate=anchor-atr*c.atr_multiple
            if c.trail_method=="Percent":
                candidate=anchor*(1-c.trail_pct/100)
            if candidate is not None:
                self.stop=max(self.stop,candidate) if self.stop is not None else candidate
        else:
            self.stop=self.limit=None

        if previous is None or cloud is None:
            return None
        old,old_gap,old_span,old_cloud,old_delayed,old_high,old_typical=previous
        cross_down=old_gap>=0>fast-slow
        price_down=old_typical is not None and past_typical is not None and old>=old_typical and p<past_typical
        if (c.add_ichi_exit or c.trail_method=="Ichi exit") and (
                price_down or cross_down and (p<a or p<min(a,b))):
            self.exit_sides=(1,)

        if self.side or p<=max(cloud,o) or c.use_ma_filter and (ma is None or p<=ma):
            return None
        trend=lagged_price is not None and p>lagged_price and old_gap<=0<fast-slow and min(fast,slow)>cloud
        prev_weak=(old_cloud is not None and old<=old_cloud or old_delayed is not None and old<=old_delayed
                   or old_high is not None and p<=old_high or old_span<=0)
        pamp=(delayed_cloud is not None and delayed_high is not None and p>max(delayed_cloud,delayed_high)
              and a>b and fast>slow and prev_weak)
        # 两个入场 ID 同侧互斥，所有退出均按相同规则处理实际多仓。
        return 1 if trend or pamp else None

    def protection_hit(self,position,bar) -> bool:
        return (self.prior_stop is not None and bar.low.as_double()<=self.prior_stop
                or self.prior_limit is not None and bar.high.as_double()>=self.prior_limit)

    def save(self) -> dict[str,bytes]:
        return {"trail":json.dumps((self.stop,self.limit)).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        self.stop,self.limit=json.loads(state.get("trail",b"[null,null]"))


class DualCloudLong(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: DualCloudLongConfig) -> None:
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
        self._signals.observe_position(side, position)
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
