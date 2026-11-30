# SPDX-License-Identifier: MPL-2.0
# © Crunchster1
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

import json
from collections import deque
from datetime import date, datetime, timezone
from math import sqrt
from statistics import pstdev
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


STRATEGY_SLUG = "crunchster-s-normalised-trend-strategy"


class NormalizedHullVolatilityTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_field: str = 'close'
    normalize_length: PositiveInt = 14
    hull_length: PositiveInt = 100
    hull_offset: int = 0
    allow_long: bool = True
    allow_short: bool = True
    stop_multiple: PositiveFloat = 1.0
    source_leverage: PositiveFloat = 1.0
    risk_target_pct: PositiveFloat = 10.0
    compound: bool = False
    compound_pct: float = 50.0
    start_date: str = '2018-01-01'
    end_date: str = '9999-01-01'
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0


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




class Signal:
    def __init__(self, config) -> None:
        if config.hull_length < 2 or config.hull_length % 2 or config.hull_offset < 0:
            raise ValueError("Use an even source Hull length and nonnegative offset")
        if config.price_field not in {"open", "high", "low", "close", "hl2", "hlc3", "ohlc4"}:
            raise ValueError("Unsupported source price")
        self.config = config
        self.start = date.fromisoformat(config.start_date)
        self.end = date.fromisoformat(config.end_date)
        if self.start > self.end:
            raise ValueError("Start date cannot follow end date")
        self.normal_returns = deque(maxlen=config.normalize_length)
        self.close_returns = deque(maxlen=14)
        self.ranges = deque(maxlen=14)
        self.cumulative = 0.0
        self.offsets = deque(maxlen=config.hull_offset + 1)
        self.half = Wma(config.hull_length // 2)
        self.full = Wma(config.hull_length)
        self.smooth = Wma(int(sqrt(config.hull_length) + .5))
        self.prior_quote = self.prior_close = self.prior_gap = None
        self.ann_vol = None
        self.side = self.observed_side = 0
        self.position = None
        self.active_stop = self.next_stop = self.open_range = None
        self.net_profit = 0.0
        self.closed_events = set()
        self.ledger_restored = False
        self.ledger_ready = True

    def observe_position(self, side, position) -> None:
        self.side, self.position = side, position

    def _momentum(self, source: float, price: float) -> float | None:
        if self.prior_quote is not None:
            self.normal_returns.append(source - self.prior_quote)
            self.close_returns.append(price - self.prior_close)
        self.prior_quote, self.prior_close = source, price
        self.ann_vol = None
        if len(self.close_returns) == 14 and price > 0:
            self.ann_vol = 100 * sqrt(365) * pstdev(self.close_returns) / price
        current = None
        if len(self.normal_returns) == self.normal_returns.maxlen:
            std = pstdev(self.normal_returns)
            if std > 0:
                self.cumulative += self.normal_returns[-1] / std
                current = self.cumulative
        self.offsets.append(current)
        if len(self.offsets) != self.offsets.maxlen or self.offsets[0] is None:
            return None
        value = self.offsets[0]
        half, full = self.half.update(value), self.full.update(value)
        smooth = self.smooth.update(2 * half - full) if half is not None and full is not None else None
        return current - smooth if current is not None and smooth is not None else None

    def update(self, bar, historical: bool = False) -> int | None:
        price, high, low = (v.as_double() for v in (bar.close, bar.high, bar.low))
        self.ranges.append(high - low)
        gap = self._momentum(price_source(bar, self.config.price_field), price)
        previous, self.prior_gap = self.prior_gap, gap
        self.active_stop = self.next_stop if self.side == self.observed_side else None
        if historical:
            return None
        if self.side and not self.observed_side:
            # 原真幅表达式使用当前收盘，结果等于当根高低差；只在此前为零时冻结。
            self.open_range = sum(self.ranges) / 14 if len(self.ranges) == 14 else None
        self.observed_side = self.side
        self.next_stop = (float(self.position.avg_px_open) - self.side * self.open_range * self.config.stop_multiple
                          if self.side and self.position is not None and self.open_range is not None else None)
        if previous is None or gap is None:
            return None
        target = 1 if previous <= 0 < gap else -1 if previous >= 0 > gap else 0
        if not target:
            return None
        period_ns = int(bar.bar_type.spec.timedelta.total_seconds()) * 1_000_000_000
        open_ns = (bar.ts_event - 1) // period_ns * period_ns
        day = datetime.fromtimestamp(open_ns // 1_000_000_000, tz=timezone.utc).date()
        can_open = self.config.allow_long if target > 0 else self.config.allow_short
        if self.ledger_ready and self.start <= day <= self.end and can_open:
            return target
        return 0 if self.side == -target else None

    def source_notional(self, equity: float, price: float, multiplier: float) -> float:
        if self.ann_vol is None or self.ann_vol <= 0 or not self.ledger_ready:
            return 0.0
        c = self.config
        amount = c.initial_capital + self.net_profit * c.compound_pct / 100 if c.compound else c.initial_capital
        cap = c.source_leverage * (c.initial_capital + self.net_profit)
        return max(0, min(amount * c.risk_target_pct / self.ann_vol, cap))

    def protection_hit(self, position, bar) -> bool:
        if self.active_stop is None:
            return False
        return bar.low.as_double() <= self.active_stop if position.is_long else bar.high.as_double() >= self.active_stop

    def record_closed(self, event) -> None:
        key = str(event.id)
        if key not in self.closed_events and event.realized_pnl is not None:
            self.closed_events.add(key)
            self.net_profit += float(event.realized_pnl)

    def save(self) -> dict[str, bytes]:
        return {"source_ledger": json.dumps((self.net_profit, sorted(self.closed_events), self.observed_side,
                                             self.open_range, self.next_stop, self.ledger_ready)).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        if "source_ledger" not in state:
            return
        profit, keys, side, opened, stop, ready = json.loads(state["source_ledger"])
        self.net_profit, self.closed_events, self.observed_side = profit, set(keys), side
        self.open_range, self.next_stop, self.ledger_ready = opened, stop, ready
        self.ledger_restored = True


class NormalizedHullVolatilityTrend(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: NormalizedHullVolatilityTrendConfig) -> None:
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
        if self._positions() and not self._signals.ledger_restored:
            self._signals.ledger_ready = False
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
        if event.instrument_id == self.config.instrument_id:
            self._signals.record_closed(event)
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
            size_multiplier = self._signals.source_notional(snapshot.current_equity, price, multiplier) / sizing_base if sizing_base > 0 else 1.0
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

    def on_save(self) -> dict[str, bytes]:
        return self._signals.save()

    def on_load(self, state: dict[str, bytes]) -> None:
        self._signals.load(state)
