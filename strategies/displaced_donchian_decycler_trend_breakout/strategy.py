# SPDX-License-Identifier: MPL-2.0
# © blitz_locked
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

from collections import deque
from math import cos, pi, sin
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


STRATEGY_SLUG = "displaced-donchian-decycler-trend-breakout"


class DisplacedDonchianDecyclerConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    displacement_start: PositiveInt = 31
    displacement_end: PositiveInt = 36
    allow_long: bool = True
    allow_short: bool = True
    use_decycler: bool = True
    decycler_period: PositiveInt = 60
    slope_period: PositiveInt = 3
    use_money: bool = True
    money_period: PositiveInt = 14
    money_smoothing: PositiveInt = 4
    atr_period: PositiveInt = 14
    stop_atr: PositiveFloat = 2.0
    take_atr: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 10000
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.9
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.99


class Signal:
    def __init__(self, config) -> None:
        c = self.config = config
        if not 1 <= c.displacement_start < c.displacement_end:
            raise ValueError("Invalid channel displacement")
        self.bars = deque(maxlen=c.displacement_end)
        self.closes = deque(maxlen=2)
        self.high_passes = deque((0.0, 0.0), maxlen=2)
        self.decycled = deque(maxlen=c.slope_period)
        angle = 0.707*2*pi/c.decycler_period
        alpha = (cos(angle)+sin(angle)-1)/cos(angle)
        self.decay, self.gain = 1-alpha, (1-alpha/2)**2
        self.flows = deque(maxlen=c.money_period)
        self.smoothed_flow = deque(maxlen=c.money_smoothing)
        self.ranges = deque(maxlen=c.atr_period)
        self.atr = self.entry_atr = self.previous_typical = None
        self.armed = None
        self.position_id = None
        self.state = 0
        self.exit_sides = set()

    def update(self, bar) -> int | None:
        c = self.config
        high, low, close = (value.as_double() for value in (bar.high, bar.low, bar.close))
        current = (high, low, close)
        # 通道本身再向后移一根。两条边界同根被突破时，原逻辑最后写入空头。
        prior = self.state
        if len(self.bars) == self.bars.maxlen:
            displaced = list(self.bars)[:-c.displacement_start]
            if high > max(item[0] for item in displaced):
                self.state = 1
            if low < min(item[1] for item in displaced):
                self.state = -1
        true_range = high-low if not self.bars else max(high-low, abs(high-self.bars[-1][2]), abs(low-self.bars[-1][2]))
        self.bars.append(current)
        if self.atr is None:
            self.ranges.append(true_range)
            if len(self.ranges) == self.ranges.maxlen:
                self.atr = sum(self.ranges)/len(self.ranges)
        else:
            self.atr += (true_range-self.atr)/c.atr_period
        high_pass = 0.0
        if len(self.closes) == 2:
            x0, x1 = self.closes
            h0, h1 = self.high_passes
            high_pass = self.gain*(close-2*x1+x0)+2*self.decay*h1-self.decay**2*h0
        self.closes.append(close)
        self.high_passes.append(high_pass)
        dec = close-high_pass
        old_dec = self.decycled[0] if len(self.decycled) == self.decycled.maxlen else None
        self.decycled.append(dec)

        typical = (high+low+close)/3
        prior_typical, self.previous_typical = self.previous_typical, typical
        if prior_typical is not None:
            flow = typical*bar.volume.as_double()
            self.flows.append((flow if typical > prior_typical else 0.0, flow if typical < prior_typical else 0.0))
        if len(self.flows) == self.flows.maxlen:
            positive = sum(v[0] for v in self.flows)
            negative = sum(v[1] for v in self.flows)
            if positive+negative > 0:
                self.smoothed_flow.append(100*positive/(positive+negative))
        money = sum(self.smoothed_flow)/len(self.smoothed_flow) if len(self.smoothed_flow)==self.smoothed_flow.maxlen else None
        self.exit_sides = set()
        if self.state == prior:
            return None
        side = self.state
        self.exit_sides.add(-side)
        allowed = c.allow_long if side > 0 else c.allow_short
        dec_pass = not c.use_decycler or (old_dec is not None and side*(close-dec) > 0 and side*(dec-old_dec)>0)
        money_pass = not c.use_money or (money is not None and side*(money-50)>0)
        if allowed and dec_pass and money_pass:
            self.entry_atr = self.atr
            return side
        return None

    def protection_hit(self, position, bar) -> bool:
        current_id = position.id
        side = 1 if position.is_long else -1
        changed = self.position_id != current_id
        prior = None if changed else self.armed
        self.position_id = current_id
        if self.entry_atr is not None:
            entry = float(position.avg_px_open)
            self.armed = (entry-side*self.entry_atr*self.config.stop_atr, entry+side*self.entry_atr*self.config.take_atr)
        if prior is None:
            return False
        stop, take = prior
        high, low = bar.high.as_double(), bar.low.as_double()
        return low <= stop or high >= take if side > 0 else high >= stop or low <= take


class DisplacedDonchianDecycler(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: DisplacedDonchianDecyclerConfig) -> None:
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
