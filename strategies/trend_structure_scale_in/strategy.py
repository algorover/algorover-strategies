# 原始逻辑作者：Quant。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, PositionSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "trend-structure-scale-in"


class StructureRetestStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt
    pivot_right: PositiveInt
    zone_max_bars: PositiveInt
    ema_length: PositiveInt
    target_pct: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2 / (length + 1)
        self.value: float | None = None

    def update(self, sample: float) -> float:
        """以第一个有效输入初始化，随后递推指数平均。"""
        if self.value is None:
            self.value = sample
        else:
            self.value += self.alpha * (sample - self.value)
        return self.value

class StructureRetestSignal:
    def __init__(self, settings: StructureRetestStrategyConfig) -> None:
        self.settings = settings
        self.ema = Ema(settings.ema_length)
        size = settings.pivot_left + settings.pivot_right + 1
        self.window: deque[tuple[float,float]] = deque(maxlen=size)
        self.index = -1
        self.last_low = self.last_high = 0
        self.bull_start = self.bear_start = 0
        self.bull_zone: tuple[float,float] | None = None
        self.bear_zone: tuple[float,float] | None = None
        self.previous: tuple[float,float] | None = None

    def update(self, opening: float, high: float, low: float, close: float) -> int:
        """返回首次回测区间时的方向。区间最早在形成后的下一根才可消费。"""
        self.index += 1
        trend = self.ema.update(close)
        self.window.append((high,low))
        self._update_pivots()
        previous = self.previous
        self.previous = (opening,close)
        if previous is None:
            return 0
        prev_open,prev_close = previous
        bull = opening < prev_close < prev_open < close
        bear = close < prev_open < prev_close < opening
        if bull and self.index - self.last_low <= 10 and self.last_low > self.bull_start and close > trend:
            self.bull_zone, self.bull_start = (opening,close), self.index
        if bear and self.index - self.last_high <= 10 and self.last_high > self.bear_start and close < trend:
            self.bear_zone, self.bear_start = (close,opening), self.index
        bull_touch = self._touches(self.bull_zone,self.bull_start,low,high)
        bear_touch = self._touches(self.bear_zone,self.bear_start,low,high)
        if bull_touch:
            self.bull_zone = None
        if bear_touch:
            self.bear_zone = None
        return int(bull_touch and close > trend) - int(bear_touch and close < trend)

    def _update_pivots(self) -> None:
        if len(self.window) < self.window.maxlen:
            return
        center = self.settings.pivot_left
        window = list(self.window)
        high,low = window[center]
        index = self.index - self.settings.pivot_right
        if high >= max(p[0] for p in window[:center]) and high > max(p[0] for p in window[center+1:]):
            self.last_high = index
        if low <= min(p[1] for p in window[:center]) and low < min(p[1] for p in window[center+1:]):
            self.last_low = index

    def _touches(self, zone: tuple[float,float] | None, start: int, low: float, high: float) -> bool:
        return zone is not None and 0 < self.index - start <= self.settings.zone_max_bars and low <= zone[1] and high >= zone[0]


class StructureRetestStrategy(Strategy):
    def __init__(self, config: StructureRetestStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not isfinite(config.target_pct) or not 0 < config.target_pct < 100:
            raise ValueError("target_pct must be between zero and 100")
        super().__init__(config)
        self.instrument = None
        self.on_reset()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        if bar.bar_type != self.config.bar_type or bar.ts_event <= self._last_bar_ns:
            return
        price = float(bar.close)
        if not isfinite(price) or price <= 0:
            return
        self._last_bar_ns = bar.ts_event
        direction = self._signal.update(float(bar.open), float(bar.high), float(bar.low), price)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        positions, working, inflight = self._execution_state()
        if self._exit_latched:
            self._advance_exit(positions, working, inflight)
            return
        if positions:
            position = positions[0]
            sign = 1 if position.side == PositionSide.LONG else -1
            limit = float(position.avg_px_open) * (1 - sign * self.config.stop_loss_pct / 100)
            if sign * (price - limit) <= 0:
                self._exit_latched = True
                self._blocked_direction = direction
                self._advance_exit(positions, working, inflight)
                return
            self._last_target_position = position.id
            self._sync_target(position, working, inflight)
            return
        self._last_target_position = self._target_blocked_for = None
        if any(order.is_reduce_only for order in working):
            self._exit_latched = True
            self._advance_exit(positions, working, inflight)
            return
        # 默认最多一笔同向开仓。已有或在途仓位期间消费结构触碰而不加仓。
        if direction and direction != self._blocked_direction and not working and not inflight:
            self._blocked_direction = direction
            self._submit_entry(price, OrderSide.BUY if direction > 0 else OrderSide.SELL)

    def _execution_state(self):
        """返回本策略已成交仓位、活动订单、在途订单。"""
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return (self.cache.positions_open(**filters), self.cache.orders_open(**filters), self.cache.orders_inflight(**filters))

    def _sync_target(self, position, working, inflight) -> None:
        assert self.instrument is not None
        if self._target_blocked_for == position.id or inflight or any(not order.is_reduce_only for order in working):
            return
        is_long = position.side == PositionSide.LONG
        signed_gain = self.config.target_pct / 100 * (1 if is_long else -1)
        level = float(position.avg_px_open) * (1 + signed_gain)
        price = self.instrument.make_price(level)
        target = next((order for order in working if "take-profit" in (order.tags or ())), None)
        if target is not None:
            if target.price != price:
                self.modify_order(target, price=price)
            return
        if not working:
            self.submit_order(self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=position.quantity,
                price=price,
                reduce_only=True,
                tags=["take-profit"],
            ))

    def _advance_exit(self, positions, working, inflight) -> None:
        for order in working:
            if order.is_reduce_only and "take-profit" not in (order.tags or ()):
                continue
            if order.client_order_id not in self._cancel_requested:
                self._cancel_requested.add(order.client_order_id)
                self.cancel_order(order)
        if working or inflight:
            return
        if positions:
            if not self._close_requested:
                self._close_requested = True
                for position in positions:
                    self.close_position(position, reduce_only=True)
            return

        self._exit_latched = self._close_requested = False
        self._cancel_requested.clear()
        self._last_target_position = self._target_blocked_for = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._advance_exit(*self._execution_state())

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._advance_exit(*self._execution_state())

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is None:
            return
        if "take-profit" in (order.tags or ()):
            # 本笔仓位停止追改单，保护性退出仍可撤掉现有挂单后继续。
            self._target_blocked_for = self._last_target_position
        elif order.is_reduce_only and self._exit_latched:
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_modify_rejected(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def _submit_entry(self, price: float, side: OrderSide) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=float(instrument.min_quantity) if instrument.min_quantity is not None else None,
                min_notional=float(instrument.min_notional) if instrument.min_notional is not None else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": float(quantity),
            },
        )
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = StructureRetestSignal(self.config)
        self._last_bar_ns = -1
        self._last_target_position = self._target_blocked_for = None
        self._blocked_direction = 0
        self._cancel_requested = set()
        self._exit_latched = self._close_requested = False
