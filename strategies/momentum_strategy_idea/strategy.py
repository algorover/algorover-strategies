# 原始逻辑作者：QuantCT。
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

STRATEGY_SLUG = "momentum-strategy-idea"


class MomentumPairStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt
    slow_length: PositiveInt
    long_only: bool
    source_stop_pct: float
    use_source_stop: bool
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class MomentumPairSignal:
    def __init__(self, settings: MomentumPairStrategyConfig) -> None:
        self.settings = settings
        self.closes: deque[float] = deque(maxlen=max(settings.fast_length,settings.slow_length)+1)
        self.fast: float | None = None
        self.slow: float | None = None

    def update(self, close: float) -> tuple[int,bool,bool]:
        """返回（入场方向，平多，平空）。混合符号可能同时要求两个持仓方向退出。"""
        settings = self.settings
        self.closes.append(close)
        self.fast = close-self.closes[-1-settings.fast_length] if len(self.closes)>settings.fast_length else None
        self.slow = close-self.closes[-1-settings.slow_length] if len(self.closes)>settings.slow_length else None
        if self.fast is None or self.slow is None:
            return 0,False,False
        enter_long = self.fast>0 and self.slow>0
        enter_short = self.fast<0 and self.slow<0 and not settings.long_only
        return int(enter_long)-int(enter_short),self.fast<0 or self.slow<0,not settings.long_only and (self.fast>0 or self.slow>0)


class MomentumPairStrategy(Strategy):
    def __init__(self, config: MomentumPairStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 1 <= config.source_stop_pct <= 25:
            raise ValueError("source_stop_pct must be between 1 and 25")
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
        self._last_price = price
        direction, close_long, close_short = self._signal.update(price)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        positions, working, inflight = self._execution_state()
        if self._exit_latched:
            duration = self.config.bar_type.spec.timedelta.value
            if self._reversal is not None and bar.ts_event - self._reversal_ts > duration:
                self._reversal = None
            self._advance_exit(positions, working, inflight)
            return
        if positions:
            position = positions[0]
            sign = 1 if position.side == PositionSide.LONG else -1
            safety_level = float(position.avg_px_open) * (1 - sign * self.config.stop_loss_pct / 100)
            risk_exit = sign * (price - safety_level) <= 0
            source_exit = close_long if sign > 0 else close_short
            if risk_exit or source_exit:
                self._exit_latched = True
                self._reversal = direction if direction == -sign and not risk_exit else None
                self._reversal_ts = bar.ts_event
                self._blocked_direction = direction if risk_exit else 0
                self._advance_exit(positions, working, inflight)
                return
            if self.config.use_source_stop:
                self._last_stop_position = position.id
                self._sync_stop(position, working, inflight)
            return
        self._last_stop_position = self._target_blocked_for = None
        if any(order.is_reduce_only for order in working):
            self._exit_latched = True
            self._advance_exit(positions, working, inflight)
            return
        if direction and direction != self._blocked_direction and not working and not inflight:
            self._open_direction(direction, price)

    def _execution_state(self):
        """返回本策略已成交仓位、活动订单、在途订单。"""
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return (self.cache.positions_open(**filters), self.cache.orders_open(**filters), self.cache.orders_inflight(**filters))

    def _open_direction(self, direction: int, price: float) -> None:
        self._blocked_direction = direction
        self._submit_entry(price, OrderSide.BUY if direction > 0 else OrderSide.SELL)


    def _sync_stop(self, position, working, inflight) -> None:
        assert self.instrument is not None
        if working or inflight or self._target_blocked_for == position.id:
            return
        is_long = position.side == PositionSide.LONG
        distance = self.config.source_stop_pct / 100
        level = float(position.avg_px_open) * (1 - distance if is_long else 1 + distance)
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if is_long else OrderSide.BUY,
            quantity=position.quantity,
            trigger_price=self.instrument.make_price(level),
            reduce_only=True,
            tags=["source-stop"],
        ))
    def _advance_exit(self, positions, working, inflight) -> None:
        for order in working:
            if order.is_reduce_only and "source-stop" not in (order.tags or ()):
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

        pending = self._reversal
        self._exit_latched = self._close_requested = False
        self._cancel_requested.clear()
        self._last_stop_position = self._target_blocked_for = self._reversal = None
        if pending is not None and not self._stopping:
            self._open_direction(pending, self._last_price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._exit_latched:
            self._advance_exit(*self._execution_state())
        else:
            # 原生止损完全成交后，下一根若信号仍有效可以重新入场。
            self._blocked_direction = 0

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or not self._exit_latched:
            return
        # 市价只减仓单被部分取消时，重新按剩余仓位平仓。止损单撤单不清除标记。
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only and "source-stop" not in (order.tags or ()):
            self._close_requested = False
        self._advance_exit(*self._execution_state())

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is None:
            return
        if "source-stop" in (order.tags or ()):
            # 本笔仓位不重复提交被拒的原止损；独立收盘保护仍有效。
            self._target_blocked_for = self._last_stop_position
        elif order.is_reduce_only and self._exit_latched:
            self._close_requested = False

    def on_order_denied(self, event) -> None:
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
        self._stopping = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = MomentumPairSignal(self.config)
        self._last_bar_ns = -1
        self._last_stop_position = self._target_blocked_for = None
        self._reversal_ts = -1
        self._stopping = False
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._exit_latched = self._close_requested = False
