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

STRATEGY_SLUG = "gandalf-project-research-system"


class GandalfLimitLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    source_fixed_quantity: float
    entry_cash: float
    max_profit_closes: PositiveInt
    max_bars: PositiveInt
    entry_gap: float
    alternate_exit: bool
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class CandlePattern:
    """返回当前根的入场形态和出场形态。下标 0 为本根，1 为上一根。"""

    def __init__(self) -> None:
        self._bars: deque[tuple[float, float, float]] = deque(maxlen=5)

    def update(self, opening: float, high: float, low: float, close: float) -> tuple[bool, bool]:
        self._bars.appendleft(((opening + close) / 2, (high + low + 2 * close) / 4, (high + low) / 2))
        if len(self._bars) < 4:
            return False, False
        body0, _, _ = self._bars[0]
        body1, weighted1, median1 = self._bars[1]
        body2, weighted2, median2 = self._bars[2]
        body3, weighted3, median3 = self._bars[3]
        entry = (
            weighted1 < median1 and median2 <= weighted1 and body2 <= weighted3
            or weighted1 < median3 and body0 < median2 and body1 < body2
        )
        if len(self._bars) < 5:
            return entry, False
        body4, _, median4 = self._bars[4]
        exit_pattern = (
            weighted1 < body1 and median2 == body3 and body1 <= body4
            or weighted2 < body0 and median4 <= weighted3 and body1 <= weighted1
        )
        return entry, exit_pattern


class GandalfLimitLong(Strategy):
    def __init__(self, config: GandalfLimitLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not isfinite(config.source_fixed_quantity) or config.source_fixed_quantity < 0:
            raise ValueError("fixed source quantity must be finite and nonnegative")
        if not isfinite(config.entry_cash) or config.entry_cash <= 0 or not isfinite(config.entry_gap):
            raise ValueError("cash and offset must be finite, with positive cash")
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
        opening, high, low, close = map(float, (bar.open, bar.high, bar.low, bar.close))
        if any(not isfinite(price) or price <= 0 for price in (opening, high, low, close)):
            return
        self._last_bar_ns = bar.ts_event
        entry, exit_pattern = self._signal.update(opening, high, low, close)
        if not allow_orders or self.instrument is None:
            return
        positions, working, inflight = self._state()
        if positions:
            self._bars_held += 1
            average = float(positions[0].avg_px_open)
            if self._bars_held > 1 and close > average:
                self._profit_closes += 1
            source_exit = (
                self._bars_held - 1 >= self.config.max_bars
                or self._profit_closes >= self.config.max_profit_closes
                or exit_pattern and (self.config.alternate_exit or close < average)
            )
            self._exit_latched |= source_exit or close <= average * (1 - self.config.stop_loss_pct / 100)
        else:
            self._bars_held = self._profit_closes = 0
        if self._exit_latched:
            self._reconcile_exit(positions, working, inflight)
            return
        if not entry or positions or inflight:
            # 无新条件时保留 L1，原策略不设失效撤单。
            return
        target = low + self.config.entry_gap
        if not isfinite(target) or target <= 0:
            return
        existing = next((order for order in working if not order.is_reduce_only), None)
        if existing is None and working:
            return
        self._submit_entry(close, target, existing)

    def _state(self):
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        return self.cache.positions_open(**filters), self.cache.orders_open(**filters), self.cache.orders_inflight(**filters)

    def _reconcile_exit(self, positions, working, inflight) -> None:
        """先撤余下 L1；撤单途中成交的数量也纳入真实平仓。"""
        for order in working:
            if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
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

    def on_order_accepted(self, event) -> None:
        # 退出信号可能早于入场订单确认，确认后立即撤余量。
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._reconcile_exit(*self._state())

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)
            order = self.cache.order(event.client_order_id)
            if order is not None and order.is_reduce_only:
                self._close_requested = False
                return
            if self._exit_latched:
                self._reconcile_exit(*self._state())

    def on_order_expired(self, event) -> None:
        self.on_order_canceled(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_position_changed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id and self._exit_latched:
            self._reconcile_exit(*self._state())

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._bars_held = self._profit_closes = 0
            if self._exit_latched:
                self._reconcile_exit(*self._state())

    def _submit_entry(self, close: float, target: float, existing=None) -> None:
        instrument = self.instrument
        assert instrument is not None
        price_object = instrument.make_price(target)
        price = float(price_object)
        if price <= 0:
            return
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=close,
                exclude_order_ids=() if existing is None else (str(existing.client_order_id),),
            )
            budget = snapshot.current_equity * float(self.config.leverage)
            # 源现金按信号收盘换算股数，实际委托限价用于敞口校验。
            base_quantity = self.config.source_fixed_quantity or self.config.entry_cash / close
            nominal = base_quantity * price
            size_multiplier = nominal / budget if budget > 0 else 1.0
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
        if existing is not None:
            if existing.price != price_object or existing.quantity != quantity:
                self.modify_order(existing, quantity=quantity, price=price_object)
            return
        self.submit_order(self.order_factory.limit(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
            price=price_object,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = CandlePattern()
        self._last_bar_ns = -1
        self._bars_held = self._profit_closes = 0
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
