# SPDX-License-Identifier: MPL-2.0
# © drhakankilic
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, obtain one at https://mozilla.org/MPL/2.0/.
from __future__ import annotations

import json
from collections import deque
from datetime import date, datetime, timezone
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


STRATEGY_SLUG = "delayed-fibo"


class VolumeFilteredFibonacciChannelLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    range_length: PositiveInt = 14
    entry_band: int = 2
    ratio2: PositiveFloat = 1.618
    ratio3: PositiveFloat = 2.618
    ratio4: PositiveFloat = 4.236
    volume_near: PositiveInt = 1
    volume_far: PositiveInt = 2
    volume_threshold: PositiveFloat = 0.1
    use_bracket: bool = True
    target_pct: PositiveFloat = 0.7
    loss_pct: PositiveFloat = 1.9
    cash_per_trade: PositiveFloat = 1000.0
    start_date: str = '2020-01-01'
    end_date: str = '2112-01-01'
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0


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


class Signal:
    def __init__(self, config) -> None:
        if not 0 <= config.entry_band <= 4 or config.loss_pct >= 100:
            raise ValueError("Invalid source band or loss percentage")
        self.config = config
        self.start = date.fromisoformat(config.start_date)
        self.end = date.fromisoformat(config.end_date)
        if self.start > self.end:
            raise ValueError("Start date cannot follow end date")
        self.ema = Ema(config.ema_length)
        self.true_range = Sma(config.range_length)
        self.volumes = deque(maxlen=config.volume_near + config.volume_far + 1)
        self.prior_close = self.prior_low = self.price = None
        self.previous = None
        self.position = None
        self.position_key = None
        self.registered = self.active = None

    def observe_position(self, side, position) -> None:
        key = str(position.id) if position is not None else None
        if key != self.position_key:
            self.registered = None
        self.position, self.position_key = position, key

    def update(self, bar, historical: bool = False) -> int | None:
        c = self.config
        close, high, low, volume = (v.as_double() for v in (bar.close, bar.high, bar.low, bar.volume))
        previous_close, self.prior_close = self.prior_close, close
        previous_low, self.prior_low = self.prior_low, low
        self.volumes.append(volume)
        if len(self.volumes) == self.volumes.maxlen:
            samples = list(self.volumes)
            far = sum(samples[:c.volume_far])
            near = sum(samples[c.volume_far:])
            if far > 0 and near / far > c.volume_threshold:
                self.price = close
        center = self.ema.update(close)
        spread = self.true_range.update(max(high - low, abs(high - previous_close), abs(low - previous_close))
                                        if previous_close is not None else None)
        self.active = self.registered
        if historical:
            if self.price is not None and spread is not None:
                self.previous = self._gaps(center, spread)
            return None
        if self.position is not None and c.use_bracket:
            self.registered = float(self.position.avg_px_open)
        crossed_in = crossed_out = False
        if self.price is not None and spread is not None:
            gaps = self._gaps(center, spread)
            prior, self.previous = self.previous, gaps
            if prior is not None:
                crossed_in = prior[0] >= 0 > gaps[0]
                crossed_out = prior[1] <= 0 < gaps[1] or prior[1] >= 0 > gaps[1]
        if self.position is not None:
            return 0 if crossed_out else None
        period_ns = int(bar.bar_type.spec.timedelta.total_seconds()) * 1_000_000_000
        open_ns = (bar.ts_event - 1) // period_ns * period_ns
        day = datetime.fromtimestamp(open_ns // 1_000_000_000, tz=timezone.utc).date()
        if self.start <= day <= self.end:
            return 1 if (crossed_in if c.entry_band else previous_low is not None and low != previous_low) else None
        return None

    def _gaps(self, center: float, spread: float) -> tuple[float, float]:
        c = self.config
        ratios = (0, 1, c.ratio2, c.ratio3, c.ratio4)
        return self.price - (center - spread * ratios[c.entry_band]), self.price - (center + spread * c.ratio3)

    def source_notional(self, equity: float, price: float, multiplier: float) -> float:
        return self.config.cash_per_trade

    def protection_hit(self, position, bar, tick: float) -> bool:
        if not self.config.use_bracket or self.active is None or tick <= 0:
            return False
        c = self.config
        loss = floor(self.active * c.loss_pct / 100 / tick + .5) * tick
        take = floor(self.active * c.target_pct / 100 / tick + .5) * tick
        # 源跟踪激活比全量止盈多 0.1%，在有效最小价步下不会抢先触发。
        return bar.low.as_double() <= self.active - loss or bar.high.as_double() >= self.active + take

    def save(self) -> dict[str, bytes]:
        return {"source_bracket": json.dumps((self.position_key, self.registered)).encode()}

    def load(self, state: dict[str, bytes]) -> None:
        self.position_key, self.registered = json.loads(state.get("source_bracket", b"[null,null]"))


class VolumeFilteredFibonacciChannelLong(Strategy):
    """在收盘 K 线上生成信号，使用单净仓与受管定量。"""

    def __init__(self, config: VolumeFilteredFibonacciChannelLongConfig) -> None:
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
