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

STRATEGY_SLUG = "grant-s-psar-signal"


class PsarNativeStopLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: float
    sar_increment: float
    sar_maximum: float
    entry_base_quantity: PositiveFloat
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class _ParabolicSarState:
    """按已收盘 K 线推进抛物线 SAR。"""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.sar: float | None = None
        self.af = start
        self.next_bar_sar: float | None = None
        self._bar_index = -1
        self._previous_low = 0.0
        self._previous_high = 0.0
        self._previous_close = 0.0
        self._second_previous_low = 0.0
        self._second_previous_high = 0.0

    def update(self, high: float, low: float, close: float) -> float | None:
        """累计已收盘 K 线，预热后返回 SAR 数值。"""
        self._bar_index += 1
        if self._bar_index == 0:
            self._previous_low = low
            self._previous_high = high
            self._previous_close = close
            return None

        first_trend_bar = False
        sar = self.next_bar_sar
        if self._bar_index == 1:
            if close > self._previous_close:
                self.uptrend = True
                self.ep = high
                previous_sar = self._previous_low
                previous_ep = high
            else:
                self.uptrend = False
                self.ep = low
                previous_sar = self._previous_high
                previous_ep = low
            first_trend_bar = True
            sar = previous_sar + self._start * (previous_ep - previous_sar)
        if sar is not None:
            if self.uptrend and sar > low:
                first_trend_bar = True
                self.uptrend = False
                sar = max(self.ep if self.ep is not None else high, high)
                self.ep = low
                self.af = self._start
            elif not self.uptrend and sar < high:
                first_trend_bar = True
                self.uptrend = True
                sar = min(self.ep if self.ep is not None else low, low)
                self.ep = high
                self.af = self._start

        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend and high > self.ep:
                self.ep = high
                self.af = min(self.af + self._increment, self._maximum)
            elif not self.uptrend and low < self.ep:
                self.ep = low
                self.af = min(self.af + self._increment, self._maximum)

        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._previous_low)
                if self._bar_index > 1:
                    sar = min(sar, self._second_previous_low)
            else:
                sar = max(sar, self._previous_high)
                if self._bar_index > 1:
                    sar = max(sar, self._second_previous_high)

        self.sar = sar
        self.next_bar_sar = (
            sar + self.af * (self.ep - sar)
            if sar is not None and self.ep is not None
            else None
        )
        self._second_previous_low = self._previous_low
        self._second_previous_high = self._previous_high
        self._previous_low = low
        self._previous_high = high
        self._previous_close = close
        return sar



class PsarStopSignal:
    """返回 SAR、买停止单挂单状态、卖停止单挂单状态。"""

    def __init__(self, config: PsarNativeStopLongConfig) -> None:
        self._sar=_ParabolicSarState(config.sar_start,config.sar_increment,config.sar_maximum)

    def update(self, high: float, low: float, close: float) -> tuple[float | None,bool,bool]:
        value=self._sar.update(high,low,close)
        return value,value is not None and value>high,value is not None and value<low


class PsarNativeStopLong(Strategy):
    def __init__(self, config: PsarNativeStopLongConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if not 0 < config.sar_start <= config.sar_maximum or not 0 < config.sar_increment <= config.sar_maximum:
            raise ValueError("Invalid SAR acceleration settings")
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
        value, entry_signal, exit_signal = self._signal.update(float(bar.high), float(bar.low), price)
        if not allow_orders or self.instrument is None:
            return
        filters = {"instrument_id": self.config.instrument_id, "strategy_id": self.id}
        positions = self.cache.positions_open(**filters)
        working = self.cache.orders_open(**filters)
        inflight = self.cache.orders_inflight(**filters)
        position = positions[0] if positions else None
        entries = [order for order in working if not order.is_reduce_only]
        stops = [order for order in working if order.is_reduce_only and "source-exit" in (getattr(order, "tags", None) or ())]
        if position is not None and price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100):
            self._exit_latched = True
        if self._exit_latched:
            for order in [*entries, *stops]:
                self._request_cancel(order)
            if working or inflight:
                return
            if position is not None:
                if not self._close_requested:
                    self._close_requested = True
                    self.close_position(position, reduce_only=True)
                return
            self._exit_latched = self._close_requested = False
            self._cancel_requested.clear()
            return
        if inflight:
            return

        if position is None:
            if stops:
                for order in stops:
                    self._request_cancel(order)
                return
            if not entry_signal:
                for order in entries:
                    self._request_cancel(order)
                self._attempted_entry = None
                return
            trigger = self.instrument.make_price(value)
            if entries:
                if entries[0].trigger_price != trigger:
                    self._request_cancel(entries[0])
                return
            if float(trigger) > price and trigger != self._attempted_entry:
                self._attempted_entry = trigger
                self._submit_entry(float(trigger))
            return

        if not entry_signal or exit_signal:
            for order in entries:
                self._request_cancel(order)
        if not exit_signal:
            for order in stops:
                self._request_cancel(order)
            return
        if entries:
            return
        trigger = self.instrument.make_price(value)
        if stops:
            old = stops[0]
            if old.trigger_price != trigger or old.leaves_qty != position.quantity:
                self._request_cancel(old)
            return
        if working:
            return
        if float(trigger) >= price:
            self._exit_latched = self._close_requested = True
            self.close_position(position, reduce_only=True)
            return
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.SELL,
            quantity=position.quantity, trigger_price=trigger, reduce_only=True, tags=["source-exit"],
        ))

    def _request_cancel(self, order) -> None:
        """Binance 不能原位修改 STOP。确认旧单终结前不提交新价。"""
        if order.client_order_id not in self._cancel_requested:
            self._cancel_requested.add(order.client_order_id)
            self.cancel_order(order)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._attempted_entry = None

    def on_order_canceled(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if event.client_order_id in self._cancel_requested:
            self._cancel_requested.discard(event.client_order_id)
            order = self.cache.order(event.client_order_id)
            if order is not None and not order.is_reduce_only:
                self._attempted_entry = None

    def on_order_rejected(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and order.is_reduce_only:
            self._exit_latched = True
            self._close_requested = False

    def on_order_denied(self, event) -> None:
        self.on_order_rejected(event)

    def on_order_cancel_rejected(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._cancel_requested.discard(event.client_order_id)

    def _submit_entry(self, price: float) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            budget = snapshot.current_equity * float(self.config.leverage)
            nominal = float(self.config.entry_base_quantity) * price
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
        self.submit_order(self.order_factory.stop_market(
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
            trigger_price=instrument.make_price(price),
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = PsarStopSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._attempted_entry = None
