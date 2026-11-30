# SPDX-License-Identifier: MPL-2.0
# © ZenAndTheArtOfTrading, TweakerID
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


STRATEGY_SLUG = "positive-bars-strategy"


class PositiveBarShareBracketsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 13
    upper: float = 70.0
    lower: float = 30.0
    direction: int = 0
    reverse: bool = False
    direct_reverse: bool = True
    use_source_protection: bool = True
    stop_type: str = 'ATR Stop'
    swing_period: PositiveInt = 10
    swing_offset: float = 2.0
    atr_period: PositiveInt = 14
    atr_multiple: PositiveFloat = 10.0
    reward_risk: PositiveFloat = 1.6
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 10000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.99


class Signal:
    def __init__(self,config) -> None:
        self.config=config
        self.bodies=deque(maxlen=config.lookback)
        self.highs=deque(maxlen=config.swing_period)
        self.lows=deque(maxlen=config.swing_period)
        self.ranges=deque(maxlen=config.atr_period)
        self.atr=self.previous_close=None
        self.position_side=0
        self.bracket=self.last_position=None
        if config.direction not in (-1,0,1) or config.stop_type not in ("Strategy Stop","Swing Lo/Hi","ATR Stop"):
            raise ValueError("Invalid direction or stop type")

    def observe_position(self,side:int) -> None:
        self.position_side=side
        if side==0:
            self.bracket=self.last_position=None

    def update(self,bar) -> int | None:
        c=self.config
        o,h,l,p=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
        self.bodies.append(p>o)
        self.highs.append(h)
        self.lows.append(l)
        prior,self.previous_close=self.previous_close,p
        true_range=h-l if prior is None else max(h-l,abs(h-prior),abs(l-prior))
        if self.atr is None:
            self.ranges.append(true_range)
            if len(self.ranges)==self.ranges.maxlen:
                self.atr=sum(self.ranges)/len(self.ranges)
        else:
            self.atr+=(true_range-self.atr)/c.atr_period
        if len(self.bodies)<self.bodies.maxlen or self.position_side and not c.direct_reverse:
            return None
        positive=sum(self.bodies)*100/len(self.bodies)
        long=positive>=c.upper
        short=positive<=c.lower
        if c.reverse:
            long,short=short,long
        side=-1 if short else 1 if long else None
        if side is not None and c.direction not in (0,side):
            return 0 if self.position_side==-side else None
        return side

    def protection_hit(self,position,bar) -> bool:
        c=self.config
        if not c.use_source_protection or c.stop_type=="Strategy Stop":
            return False
        side=1 if position.is_long else -1
        h,l=(v.as_double() for v in (bar.high,bar.low))
        key=(str(position.id),float(position.quantity))
        previous=self.bracket if self.last_position and self.last_position[0]==key[0] else None
        if self.last_position!=key:
            self.last_position=key
            self.bracket=None
            stop=None
            # 原 valuewhen 在实际仓位数量变化当根锁定相应阈值。
            if c.stop_type=="ATR Stop" and self.atr is not None:
                center=(bar.open.as_double()+h+l+bar.close.as_double())/4
                stop=center-side*self.atr*c.atr_multiple
            elif c.stop_type=="Swing Lo/Hi":
                stop=min(self.lows)*(1-c.swing_offset/100) if side>0 else max(self.highs)*(1+c.swing_offset/100)
            if stop is not None:
                entry=float(position.avg_px_open)
                self.bracket=(stop,entry+(entry-stop)*c.reward_risk)
        if previous is None:
            return False
        stop,target=previous
        return l<=stop or h>=target if side>0 else h>=stop or l<=target

    def save(self) -> dict[str,bytes]:
        return {"positive_bar_bracket":json.dumps([self.last_position,self.bracket]).encode()}

    def load(self, state: dict[str,bytes]) -> None:
        if "positive_bar_bracket" in state:
            position,bracket=json.loads(state["positive_bar_bracket"])
            self.last_position=tuple(position) if position else None
            self.bracket=tuple(bracket) if bracket else None


class PositiveBarShareBrackets(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: PositiveBarShareBracketsConfig) -> None:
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
        self._signals.observe_position(side)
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
