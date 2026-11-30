from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class ConsecutiveUpDownNDaysConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_bars_up: PositiveInt = 1
    consecutive_bars_down: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class ConsecutiveUpDownNDays(Strategy):
    """Trade stop entries after consecutive rising or falling closes.

    FMZ strategy 426464 submits a buy stop one tick above the signal bar high
    and a sell stop one tick above its low. Each order remains pending under
    its side-specific entry ID until filled or replaced by another signal.
    This port evaluates those resting stops against the next completed bar
    before updating either stop from the current close sequence.
    """

    def __init__(self, config: ConsecutiveUpDownNDaysConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._up_count = 0
        self._down_count = 0
        self._buy_stop: float | None = None
        self._sell_stop: float | None = None
        self._pending_target = 0
        self._blocked_target = 0
        self._closing_for_reversal = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_sequence(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._trigger_resting_stops(bar)
        up_signal, down_signal = self._update_sequence(bar.close.as_double())
        tick = self.instrument.price_increment.as_double()
        if up_signal:
            self._buy_stop = bar.high.as_double() + tick
        if down_signal:
            self._sell_stop = bar.low.as_double() + tick
        if self._pending_target:
            self._rebalance(self._pending_target, bar.close.as_double())

    def _update_sequence(self, close: float) -> tuple[bool, bool]:
        """Advance close counters and return ``(buy_signal, sell_signal)``."""
        if self._previous_close is None:
            self._previous_close = close
            return False, False
        if close > self._previous_close:
            self._up_count += 1
            self._down_count = 0
        elif close < self._previous_close:
            self._up_count = 0
            self._down_count += 1
        else:
            self._up_count = 0
            self._down_count = 0
        self._previous_close = close
        return (
            self._up_count >= int(self.config.consecutive_bars_up),
            self._down_count >= int(self.config.consecutive_bars_down),
        )

    def _trigger_resting_stops(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()

        # Pine's broker emulator visits the nearer extreme first.
        buy_hit = self._buy_stop is not None and high >= self._buy_stop
        sell_hit = self._sell_stop is not None and low <= self._sell_stop
        if buy_hit and sell_hit:
            buy_distance = abs(open_price - self._buy_stop)
            sell_distance = abs(open_price - self._sell_stop)
            if buy_distance <= sell_distance:
                self._set_target(1)
                self._buy_stop = None
            else:
                self._set_target(-1)
                self._sell_stop = None
        elif buy_hit:
            self._set_target(1)
            self._buy_stop = None
        elif sell_hit:
            self._set_target(-1)
            self._sell_stop = None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _set_target(self, desired: int) -> None:
        # 同一已拒绝目标不自动重试；反向触发允许覆盖等待中的目标。
        if desired != self._blocked_target:
            self._pending_target = desired
            self._blocked_target = 0

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if (order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)) and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._closing_for_reversal:
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._closing_for_reversal = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            if not self._closing_for_reversal:
                self._closing_for_reversal = True
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._closing_for_reversal = False
        self._pending_target = 0
        quantity = self._quantity(price)
        if quantity is None:
            self._blocked_target = desired
            return
        self.submit_order(self.order_factory.market(
            instrument_id=trade_id, order_side=side, quantity=quantity,
        ))
        self._blocked_target = desired

    def _quantity(self, price: float):
        """按 Runtime 当前权益、已成交及未成交开仓敞口裁剪订单。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="consecutive-up-down-n-days", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consecutive-up-down-n-days", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pending_target = 0
        self._blocked_target = 0
        self._closing_for_reversal = False
        self._previous_close = None
        self._up_count = 0
        self._down_count = 0
        self._buy_stop = None
        self._sell_stop = None
