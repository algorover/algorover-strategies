# SPDX-License-Identifier: MPL-2.0
# © sharatgbhat
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from math import floor, log10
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


STRATEGY_SLUG = "weis-chop-strategy"


class WeisWaveChopBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    assignment: str = 'ATR'
    assignment_value: PositiveFloat = 14.0
    price_source: str = 'Close'
    chop_period: PositiveInt = 14
    daily_loss_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.15


class Signal:
    def __init__(self, config) -> None:
        c = self.config = config
        if c.assignment not in ("ATR","Traditional","Part of Price") or c.price_source not in ("Close","Open / Close","High / Low"):
            raise ValueError("Invalid wave range settings")
        if c.chop_period < 2 or not 0 < c.daily_loss_pct <= 100:
            raise ValueError("Invalid choppiness or daily loss parameter")
        self.ranges = deque(maxlen=c.chop_period)
        self.highs = deque(maxlen=c.chop_period)
        self.lows = deque(maxlen=c.chop_period)
        self.atr_seed = deque(maxlen=max(1,floor(c.assignment_value+0.5)))
        self.previous_close = self.previous_chop = self.ema = self.atr = None
        self.wave_close = 0.0
        self.wave_direction = 0
        self.arm_buy = False
        self.armed_for = None
        self.day = None
        self.peak = None
        self.daily_halt = self.permanent_halt = False

    def update(self, bar) -> int | None:
        c = self.config
        opened, high, low, close = (v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
        prior, self.previous_close = self.previous_close, close
        true_range = high-low if prior is None else max(high-low,abs(high-prior),abs(low-prior))
        self.ranges.append(true_range)
        self.highs.append(high)
        self.lows.append(low)
        self.ema = close if self.ema is None else self.ema+2/9*(close-self.ema)
        if c.assignment == "ATR":
            if self.atr is None:
                self.atr_seed.append(true_range)
                if len(self.atr_seed) == self.atr_seed.maxlen:
                    self.atr = sum(self.atr_seed)/len(self.atr_seed)
            else:
                self.atr += (true_range-self.atr)/self.atr_seed.maxlen
            brick = self.atr
        elif c.assignment == "Traditional":
            brick = c.assignment_value
        else:
            brick = close/c.assignment_value
        if brick is not None:
            upper, lower = {
                "Close": (close,close), "Open / Close": (max(opened,close),min(opened,close)), "High / Low": (high,low),
            }[c.price_source]
            if upper > self.wave_close+brick:
                self.wave_close, self.wave_direction = upper, 1
            elif lower < self.wave_close-brick:
                self.wave_close, self.wave_direction = lower, -1
        chop = None
        width = max(self.highs)-min(self.lows)
        if width > 0 and len(self.ranges)==self.ranges.maxlen:
            chop = 100*log10(sum(self.ranges)/width)/log10(c.chop_period)
        before, self.previous_chop = self.previous_chop, chop
        self.arm_buy = False
        if before is None or chop is None or not before >= 61.8 > chop:
            return None
        if close > self.ema and self.wave_direction > 0:
            return 1
        if close < self.ema and self.wave_direction < 0:
            # 两条保护调用都位于做空分支，只有 Buy 的 when 条件可达。
            self.arm_buy = True
            return -1
        return None

    def session_open(self, bar, portfolio, cache, instrument_id) -> bool:
        seconds = bar.ts_event/1e9-bar.bar_type.spec.timedelta.total_seconds()
        today = datetime.fromtimestamp(seconds,UTC).date().isoformat()
        if self.day != today:
            self.day, self.peak, self.daily_halt = today, None, self.permanent_halt
        if self.daily_halt:
            return False
        try:
            equity = account_exposure_snapshot(
                portfolio,cache,[instrument_id],fallback_price=bar.close.as_double(),
            ).current_equity
        except OrderSizingError:
            return False
        if equity <= 0:
            self.permanent_halt = self.daily_halt = True
            return False
        self.peak = equity if self.peak is None else max(self.peak,equity)
        self.daily_halt = equity <= self.peak*(1-self.config.daily_loss_pct/100)
        return not self.daily_halt

    def protection_hit(self, position, bar, tick: float) -> bool:
        if not position.is_long:
            return False
        armed = self.armed_for == position.id
        if self.arm_buy:
            self.armed_for = position.id
        if not armed:
            return False
        entry = float(position.avg_px_open)
        return bar.high.as_double() >= entry+20*tick or bar.low.as_double() <= entry-10*tick

    def save(self) -> dict[str,bytes]:
        return {"daily_equity_gate":json.dumps([self.day,self.peak,self.daily_halt,self.permanent_halt]).encode()}

    def load(self, state: dict[str,bytes]) -> None:
        if "daily_equity_gate" in state:
            self.day,self.peak,self.daily_halt,self.permanent_halt=json.loads(state["daily_equity_gate"])


class WeisWaveChopBreakout(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: WeisWaveChopBreakoutConfig) -> None:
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
        if not self._signals.session_open(bar, self.portfolio, self.cache, self.config.instrument_id):
            target = 0 if self._signals.daily_halt else None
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
        if self._signals.protection_hit(position, bar, float(self.instrument.price_increment)):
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
