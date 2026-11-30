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

STRATEGY_SLUG = "fast-scalper-with-stops"


class FastEmaNativeStopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt
    slow_length: PositiveInt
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

class FastEmaCross:
    """快慢 EMA 的交叉给出市价反转方向。"""

    def __init__(self, config: FastEmaNativeStopFlipConfig) -> None:
        self._fast,self._slow=Ema(config.fast_length),Ema(config.slow_length)
        self._prior: float | None=None

    def update(self, price: float) -> tuple[int,bool,bool]:
        previous,self._prior=self._prior,self._fast.update(price)-self._slow.update(price)
        if previous is None:
            return 0,False,False
        return int(previous<=0<self._prior)-int(self._prior<0<=previous),False,False


class FastEmaNativeStopFlip(Strategy):
    def __init__(self, config: FastEmaNativeStopFlipConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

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

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stops = [order for order in working if self._is_source_stop(order)]
        position = positions[0] if positions else None
        source_stop = self._protected_reference(position) if position is not None else None
        stop_hit = any(self._stop_hit(position, price) for position in positions)
        if position is not None and not stops and not self._exit_latched:
            # 入场尚未终结或恢复缺保护时，用收盘穿线锁定减仓。
            long_position = position.side == PositionSide.LONG
            stop_hit = stop_hit or source_stop is None or (
                price <= source_stop if long_position else price >= source_stop
            )
        if not positions and stops:
            self._exit_latched = True
        if stop_hit:
            self._blocked_direction = direction
            self._exit_latched = True
            self._reversal = None
        side = None
        if direction and direction != self._blocked_direction:
            side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if positions and not self._exit_latched:
            position = positions[0]
            long_position = position.side == PositionSide.LONG
            opposing = side == (OrderSide.SELL if long_position else OrderSide.BUY)
            exit_signal = close_long if long_position else close_short
            if opposing or exit_signal:
                self._exit_latched = True
                self._reversal = side if opposing else None
                self._reversal_ts = bar.ts_event
                self._reversal_price = price
        if self._exit_latched:
            if self._reversal is not None and bar.ts_event - self._reversal_ts > self.config.bar_type.spec.timedelta.value:
                self._reversal = None
            if working or inflight:
                # 部分成交后先撤未成交入场，终结后根据真实仓位提交只减仓订单。
                for order in working:
                    if (not order.is_reduce_only or self._is_source_stop(order)) and order.client_order_id not in self._cancel_requested:
                        self._cancel_requested.add(order.client_order_id)
                        self.cancel_order(order)
                return
            if positions:
                if not self._close_requested:
                    self._close_requested = True
                    for position in positions:
                        self.close_position(position, reduce_only=True)
                return
            self._clear_exit()

        if position is not None:
            if source_stop is not None:
                self._sync_source_stop(position, source_stop, price, working, inflight)
            return
        if working or inflight:
            return
        if side is not None:
            self._blocked_direction = direction
            self._submit_entry(price, side)

    def _stop_hit(self, position, price: float) -> bool:
        ratio = self.config.stop_loss_pct / 100
        entry = float(position.avg_px_open)
        if position.side == PositionSide.LONG:
            return price <= entry * (1 - ratio)
        return price >= entry * (1 + ratio)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._reversal is None:
            return
        instrument_id = self.config.instrument_id
        if (
            self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ):
            return
        side = self._reversal
        reference = self._reversal_price
        self._reversal = None
        self._clear_exit()
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._submit_entry(self._last_price, side, signal_price=reference)

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

    @staticmethod
    def _is_source_stop(order) -> bool:
        return order.is_reduce_only and "source-stop" in (getattr(order, "tags", None) or ())

    def _protected_reference(self, position) -> float | None:
        """优先从实际开仓单标签找信号价所产生的原保护距离。"""
        opening_id = getattr(position, "opening_order_id", None)
        opening = self.cache.order(opening_id) if opening_id is not None else None
        if opening is not None:
            for tag in opening.tags or ():
                if tag.startswith("source-reference:"):
                    return float(tag.split(":", 1)[1])
        return self._entry_stop

    def _sync_source_stop(self, position, reference: float, price: float, working, inflight) -> None:
        if working or inflight:
            return
        long_position = position.side == PositionSide.LONG
        trigger = self.instrument.make_price(reference)
        if (long_position and float(trigger) >= price) or (not long_position and float(trigger) <= price):
            # 已跳过触发位时只减仓，避免提交位置无效的新条件单。
            self._exit_latched = self._close_requested = True
            self.close_position(position, reduce_only=True)
            return
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if long_position else OrderSide.BUY,
            quantity=position.quantity,
            trigger_price=trigger,
            reduce_only=True,
            tags=["source-stop"],
        ))

    def on_order_canceled(self, event) -> None:
        # 反手也可能先等孤立保护单终结，归零与无挂单二者缺一不可。
        self.on_position_closed(event)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            if self._is_source_stop(order):
                self._exit_latched = True
                self._reversal = None
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def _submit_entry(self, price: float, side: OrderSide, *, signal_price: float | None = None) -> None:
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
        reference = price if signal_price is None else signal_price
        self._entry_stop = reference * (.99 if side == OrderSide.BUY else 1.01)
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
            tags=[f"source-reference:{self._entry_stop!r}"],
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = FastEmaCross(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._reversal_price: float | None = None
        self._entry_stop: float | None = None
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
