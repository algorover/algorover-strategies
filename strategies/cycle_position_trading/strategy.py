# 原始逻辑作者：I11L。
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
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

STRATEGY_SLUG = "cycle-position-trading"


class CyclePositionLongStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    mode: str
    sma_length: PositiveInt
    trend_lag: PositiveInt
    loss_factor: float
    profit_factor: float
    entry_cash: float
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class CyclePositionSignal:
    def __init__(self, settings: CyclePositionLongStrategyConfig) -> None:
        self.settings=settings
        self.prices: deque[float]=deque(maxlen=max(settings.sma_length,settings.trend_lag+1))
        self.average: float | None=None

    def update(self, close: float) -> tuple[int,bool]:
        """返回（开多方向，趋势条件退出）。仓位盈亏条件按实际均价另算。"""
        self.prices.append(close)
        if len(self.prices)<self.settings.sma_length:
            return 0,False
        values=list(self.prices)
        self.average=sum(values[-self.settings.sma_length:])/self.settings.sma_length
        if self.settings.mode=="Buy Downtrend":
            return int(close<self.average),close>self.average*1.05
        lag=self.settings.trend_lag
        enter=len(values)>lag and close>self.average and values[-1-lag]>self.average
        return int(enter),close<self.average*.95


class CyclePositionLongStrategy(Strategy):
    def __init__(self, config: CyclePositionLongStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.mode not in {"Buy Uptrend","Buy Downtrend"}:
            raise ValueError("Unknown long entry mode")
        if any(not isfinite(value) or value<=0 for value in (config.loss_factor,config.profit_factor)):
            raise ValueError("Source price factors must be finite and positive")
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
        direction, trend_exit = self._signal.update(price)
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        positions, working, inflight = self._execution_state()
        if self._exit_latched:
            self._advance_exit(positions,working,inflight)
            return
        if positions:
            position=positions[0]
            average=float(position.avg_px_open)
            if price<=average*(1-self.config.stop_loss_pct/100):
                self._exit_latched=True
                self._blocked_direction=direction
                self._advance_exit(positions,working,inflight)
                return
            source_exit=trend_exit or price<average*self.config.loss_factor or price>average*self.config.profit_factor
            if source_exit:
                self._last_target_position=position.id
                self._sync_target(position,working,inflight,price)
            return
        self._last_target_position=self._target_blocked_for=None
        if any(order.is_reduce_only for order in working):
            self._exit_latched=True
            self._advance_exit(positions,working,inflight)
            return
        if direction and direction!=self._blocked_direction and not working and not inflight:
            self._blocked_direction=direction
            self._submit_entry(price,OrderSide.BUY)

    def _execution_state(self):
        """返回本策略已成交仓位、活动订单、在途订单。"""
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return (self.cache.positions_open(**filters), self.cache.orders_open(**filters), self.cache.orders_inflight(**filters))

    def _sync_target(self, position, working, inflight, close: float) -> None:
        assert self.instrument is not None
        if self._target_blocked_for == position.id or inflight or any(not order.is_reduce_only for order in working):
            return
        price = self.instrument.make_price(close)
        target = next((order for order in working if "take-profit" in (order.tags or ())), None)
        if target is not None:
            if target.price != price:
                self.modify_order(target, price=price)
            return
        if not working:
            self.submit_order(self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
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
        if event.instrument_id != self.config.instrument_id:
            return
        if self._exit_latched:
            self._advance_exit(*self._execution_state())
        else:
            # 原生目标正常成交后，后续 K 线仍可按持续信号重新开仓。
            self._blocked_direction = 0

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or not self._exit_latched:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only and "take-profit" not in (order.tags or ()):
            self._close_requested = False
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
            # 固定现金目标经托管定量折为当前权益预算的倍率。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = float(self.config.entry_cash) / budget if budget > 0 else 1.0
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                strategy_size_multiplier=size_multiplier,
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
        self._signal = CyclePositionSignal(self.config)
        self._last_bar_ns = -1
        self._last_target_position = self._target_blocked_for = None
        self._blocked_direction = 0
        self._cancel_requested = set()
        self._exit_latched = self._close_requested = False
