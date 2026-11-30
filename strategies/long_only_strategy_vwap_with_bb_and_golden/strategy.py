# SPDX-License-Identifier: MPL-2.0
# © mohanee
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from statistics import pstdev
from zoneinfo import ZoneInfo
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


STRATEGY_SLUG = "long-only-strategy-vwap-with-bb-and-golden"


class StockVwapBandTwoLayerLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 50
    slow_length: PositiveInt = 200
    band_length: PositiveInt = 7
    band_multiple: PositiveFloat = 2.0
    band_source: str = 'close'
    band_mode: str = 'price'
    max_entries: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 0.1


class Ema:
    def __init__(self,n:int) -> None:
        self.alpha=2/(n+1)
        self.value=None

    def update(self,value:float) -> float:
        self.value=value if self.value is None else self.value+self.alpha*(value-self.value)
        return self.value


def price_source(bar, source: str) -> float:
    o,h,l,p=(v.as_double() for v in (bar.open,bar.high,bar.low,bar.close))
    return {"open":o,"high":h,"low":l,"close":p,"hl2":(h+l)/2,"hlc3":(h+l+p)/3,"ohlc4":(o+h+l+p)/4}[source]




class Signal:
    def __init__(self, config) -> None:
        self.config = config
        price_source_check = {"open", "high", "low", "close", "hl2", "hlc3", "ohlc4"}
        if config.band_source not in price_source_check:
            raise ValueError("Unsupported band source")
        if config.band_mode not in {"price", "percent_b"} or config.max_entries != 2:
            raise ValueError("Use a supported band mode and the original two-entry limit")
        self.fast = Ema(config.fast_length)
        self.slow = Ema(config.slow_length)
        self.band = deque(maxlen=config.band_length)
        self.closes = deque(maxlen=10)
        self.percentages = deque(maxlen=10)
        self.day = None
        self.volume = self.price_volume = 0.0
        self.previous_distance = None
        self.position = None
        self.entries = set()

    def observe_position(self, side, position) -> None:
        self.position = position

    def update(self, bar, historical: bool = False) -> int | None:
        c = self.config
        opened, price, volume = (v.as_double() for v in (bar.open, bar.close, bar.volume))
        day = datetime.fromtimestamp(bar.ts_event // 1_000_000_000, tz=ZoneInfo("America/New_York")).date()
        if day != self.day:
            self.day = day
            self.volume = self.price_volume = 0.0
        self.volume += volume
        self.price_volume += price * volume
        vwap = self.price_volume / self.volume if self.volume > 0 else None
        trend = self.fast.update(price) > self.slow.update(price)
        band_input = price_source(bar, c.band_source)
        self.band.append(band_input)
        delta = None
        if len(self.band) == c.band_length:
            center = sum(self.band) / c.band_length
            deviation = c.band_multiple * pstdev(self.band)
            lower, upper = center - deviation, center + deviation
            delta = price - upper
            # 原 BB 分支把过去收盘与当前下轨比较，%B 分支取每根自身的下轨。
            dip = (any(close < lower for close in self.closes) if c.band_mode == "price"
                   else any(value is not None and value <= 0 for value in self.percentages))
            self.percentages.append((band_input - lower) / (upper - lower) if upper > lower else None)
        previous, self.previous_distance = self.previous_distance, delta
        self.closes.append(price)
        if historical or vwap is None:
            return None
        if self.position is not None:
            if previous is not None and delta is not None and previous <= 0 < delta:
                return 0
            if float(self.position.quantity) >= 1 and price < float(self.position.avg_px_open) and price > vwap:
                return 1
            return None
        if delta is not None and delta < 0 and trend and opened < price and price > vwap and dip:
            return 1
        return None

    def source_notional(self, equity: float, price: float, multiplier: float) -> float:
        return price * multiplier

    def save(self) -> dict[str, bytes]:
        return {"filled_opening_ids": json.dumps(sorted(self.entries)).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        self.entries = set(json.loads(state.get("filled_opening_ids", b"[]")))


class StockVwapBandTwoLayerLong(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: StockVwapBandTwoLayerLongConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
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
                rounder=lambda raw: instrument.make_qty(int(raw) if c.instrument_id.venue.value == "ALPACA" else raw, round_down=True),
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
