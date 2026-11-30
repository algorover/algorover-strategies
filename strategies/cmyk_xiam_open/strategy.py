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


STRATEGY_SLUG = "cmyk-xiam-open"


class VolumeForceRelativeMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    force_length: PositiveInt = 250
    force_fast: PositiveInt = 130
    force_slow: PositiveInt = 250
    use_volume: bool = True
    replacement_volume_source: str = 'open'
    rmi_length: PositiveInt = 250
    rmi_lag: PositiveInt = 20
    rmi_low: float = -15
    rmi_high: float = 15
    active_length: PositiveInt = 20
    active_lag: PositiveInt = 5
    active_low: float = -40
    active_high: float = 40
    max_entries: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 50
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1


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




class RelativeMomentum:
    def __init__(self,length:int,lag:int) -> None:
        self.close=deque(maxlen=lag+1)
        self.gain,self.loss=Ema(length),Ema(length)

    def update(self,price:float) -> float | None:
        self.close.append(price)
        if len(self.close)!=self.close.maxlen:
            return None
        move=price-self.close[0]
        inc=self.gain.update(max(move,0))
        dec=self.loss.update(max(-move,0))
        return 50-100/(1+inc/dec) if dec else 0


class Signal:
    def __init__(self,config) -> None:
        self.config=config
        self.price,self.volume=Sma(config.force_length),Sma(config.force_length)
        self.fast,self.slow=Sma(config.force_fast),Sma(config.force_slow)
        self.rmi=RelativeMomentum(config.rmi_length,config.rmi_lag)
        self.active_rmi=RelativeMomentum(config.active_length,config.active_lag)
        self.previous_price=self.previous_volume=self.previous_force=None
        self.phase=0
        self.entries=set()
        self.tracked_position=None
        self.active=None

    def observe_position(self,side,position) -> None:
        if position is None:
            return
        key=str(position.id)
        if self.tracked_position is not None and self.tracked_position!=key:
            self.entries.clear()
        self.tracked_position=key

    def update(self,bar) -> int | None:
        c=self.config
        close=bar.close.as_double()
        volume=bar.volume.as_double() if c.use_volume else price_source(bar,c.replacement_volume_source)
        price_avg,vol_avg=self.price.update(close),self.volume.update(volume)
        p,self.previous_price=self.previous_price,price_avg
        v,self.previous_volume=self.previous_volume,vol_avg
        force=(price_avg-p)*10000/v if price_avg is not None and p is not None and v else None
        fast,slow=self.fast.update(force),self.slow.update(force)
        phase_value=fast-slow if fast is not None and slow is not None else None
        old,self.previous_force=self.previous_force,phase_value
        rmi,active=self.rmi.update(close),self.active_rmi.update(close)
        if old is not None and phase_value is not None:
            if old<=0<phase_value:
                if slow<0:
                    self.phase=1
                elif slow>0 and self.phase==-1:
                    self.phase=0
            if old>=0>phase_value:
                if slow>0:
                    self.phase=-1
                elif slow<0 and self.phase==1:
                    self.phase=0
        # 扫描、均线偏移和图形退出没有连到真实订单。实际只按动量极值进场及反手。
        if rmi is None or active is None:
            return None
        if self.phase==1 and rmi<c.rmi_low and active<c.active_low:
            return 1
        if self.phase==-1 and rmi>c.rmi_high and active>c.active_high:
            return -1
        return None

    def save(self) -> dict[str,bytes]:
        return {"entries":json.dumps((self.tracked_position,sorted(self.entries))).encode()}

    def load(self,state:dict[str,bytes]) -> None:
        self.tracked_position,entries=json.loads(state.get("entries",b"[null,[]]"))
        self.entries=set(entries)


class VolumeForceRelativeMomentum(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: VolumeForceRelativeMomentumConfig) -> None:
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
        price = bar.close.as_double()
        positions = self._positions()
        position = positions[0] if positions else None
        side = 0 if position is None else (1 if position.is_long else -1)
        self._signals.observe_position(side, position)
        target = self._signal(bar)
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
        if position is not None and target == side:
            if 0 < len(self._signals.entries) < self.config.max_entries:
                self._enter(target, price)
            return
        if target is None or target == side:
            return
        if position is not None:
            if target:
                self._deferred_entry = (position.id, target, price)
            self.close_position(position, reduce_only=True)
        elif target:
            self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and not self._positions():
            self._signals.entries.clear()
            self._signals.tracked_position = None
            self._signals.active = None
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

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)

    def on_order_filled(self, event) -> None:
        # 部分成交即占一层。同一开仓订单的后续成交只推进实际仓量，不再计层。
        opening = self._opening
        if opening is not None and event.client_order_id == opening.client_order_id:
            self._signals.entries.add(str(event.client_order_id))
