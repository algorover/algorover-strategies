# 原始逻辑作者：exlux99。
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

STRATEGY_SLUG = "time-based-crypto-daytrade-strategy"


class AtrCalendarStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_slow_length: PositiveInt
    atr_fast_length: PositiveInt
    entry_hour: int
    exit_hour: int
    monday: bool
    tuesday: bool
    wednesday: bool
    thursday: bool
    friday: bool
    saturday: bool
    sunday: bool
    warmup_days: PositiveInt
    stop_loss_pct: PositiveFloat


class WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self._seed = deque(maxlen=length)
        self.value: float | None = None

    def update(self, true_range: float) -> float | None:
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + true_range) / self.length
        return self.value


class AtrCalendarSignal:
    def __init__(self, config: AtrCalendarStrategyConfig) -> None:
        self.slow = WilderAtr(config.atr_slow_length)
        self.fast = WilderAtr(config.atr_fast_length)
        self.entry_hour = config.entry_hour
        self.exit_hour = config.exit_hour
        self.allowed = (
            config.monday, config.tuesday, config.wednesday, config.thursday,
            config.friday, config.saturday, config.sunday,
        )
        self.duration_ns = int(config.bar_type.spec.timedelta.value)
        self.previous: float | None = None

    def update(self, high: float, low: float, close: float, ts_event: int) -> tuple[bool, bool]:
        """返回（允许在本根入场，触发按时平仓）。日期规则按 K 线开盘标签。"""
        from datetime import datetime, timezone

        previous = self.previous
        self.previous = close
        true_range = high - low if previous is None else max(high - low, abs(high - previous), abs(low - previous))
        slow, fast = self.slow.update(true_range), self.fast.update(true_range)
        # Binance 收盘事件可能在整点或整点前 1 毫秒，均映射到同一根开盘标签。
        opening_ns = (ts_event - 1) // self.duration_ns * self.duration_ns
        time = datetime.fromtimestamp(opening_ns // 1_000_000_000, tz=timezone.utc)
        enter = self.allowed[time.weekday()] and time.hour == self.entry_hour and (
            slow is not None and fast is not None and slow > fast
        )
        return enter, any(self.allowed) and time.hour == self.exit_hour


class AtrCalendarStrategy(Strategy):
    def __init__(self, config: AtrCalendarStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.bar_type.spec.timedelta != timedelta(hours=1):
            raise ValueError("the UTC calendar requires one-hour bars")
        if not 0 <= config.entry_hour < 24 or not 0 <= config.exit_hour < 24:
            raise ValueError("UTC hours must be between 0 and 23")
        if config.entry_hour == config.exit_hour:
            raise ValueError("entry_hour and exit_hour must differ")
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
        enter, exit_signal = self._signal.update(float(bar.high), float(bar.low), price, bar.ts_event)
        if not allow_orders or self.instrument is None:
            return
        if not enter:
            self._entry_blocked = False

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        if positions and (
            exit_signal or any(
                price <= float(position.avg_px_open) * (1 - self.config.stop_loss_pct / 100)
                for position in positions
            )
        ):
            self._exit_latched = True
            self._entry_blocked = enter

        if self._exit_latched:
            if working or inflight:
                # 先撤仍在工作的开仓单。撤单与成交竞态结束后再读取实际仓位。
                for order in working:
                    if not order.is_reduce_only and order.client_order_id not in self._cancel_requested:
                        self._cancel_requested.add(order.client_order_id)
                        self.cancel_order(order)
                return
            if positions:
                if not self._close_requested:
                    self._close_requested = True
                    for position in positions:
                        self.close_position(position, reduce_only=True)
                return
            self._exit_latched = False
            self._close_requested = False
            self._cancel_requested.clear()
            return
        if positions or working or inflight:
            return
        if enter and not self._entry_blocked:
            # 每个连续信号只提交一次。定量拒绝、订单拒绝或安全退出后需等待信号复位。
            self._entry_blocked = True
            self._submit_entry(price)

    def _submit_entry(self, price: float) -> None:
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
            instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity,
        ))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signal = AtrCalendarSignal(self.config)
        self._last_bar_ns = -1
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested = set()
        self._entry_blocked = False
