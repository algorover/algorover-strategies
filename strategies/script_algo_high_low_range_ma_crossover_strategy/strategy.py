# 原始逻辑作者：Script_Algo。
# SPDX-License-Identifier: MIT
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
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

STRATEGY_SLUG = "script-algo-high-low-range-ma-crossover-strategy"


class RangeAverageCrossStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    small_length: PositiveInt
    large_length: PositiveInt
    average_kind: str
    entry_base_quantity: PositiveFloat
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
class StreamingAverage:
    def __init__(self, kind: str, length: int) -> None:
        self.kind = kind
        self.values: deque[tuple[float, float]] = deque(maxlen=length)
        self.length = length
        self.smoothed: float | None = None

    def update(self, value: float, volume: float) -> float | None:
        """输入一个价量样本，未达到窗口或成交量为零时返回 None。"""
        self.values.append((value, volume))
        if self.kind == "EMA":
            if self.smoothed is None:
                self.smoothed = value
            else:
                self.smoothed += 2 / (self.length + 1) * (value - self.smoothed)
            return self.smoothed
        if len(self.values) < self.length:
            return None
        if self.kind == "VWMA":
            weight = sum(volume for _, volume in self.values)
            return sum(price * volume for price, volume in self.values) / weight if weight else None
        if self.kind == "WMA":
            weight = self.length * (self.length + 1) / 2
            return sum(i * price for i, (price, _) in enumerate(self.values, 1)) / weight
        average = sum(price for price, _ in self.values) / self.length
        if self.kind == "RMA":
            self.smoothed = average if self.smoothed is None else self.smoothed + (value - self.smoothed) / self.length
            return self.smoothed
        return average



class RangeAverage:
    def __init__(self, kind: str, length: int) -> None:
        self.layers = tuple(Ema(length) for _ in range({"DEMA":2,"TEMA":3}.get(kind,0)))
        self.average=StreamingAverage("RMA" if kind=="SSMA" else kind,length) if not self.layers else None

    def update(self, value: float, volume: float) -> float | None:
        """多级名称沿用源参数，其中二级和三级模式直接串联 EMA。"""
        if self.average is not None:
            return self.average.update(value,volume)
        for average in self.layers:
            value=average.update(value)
        return value


class RangeAverageCrossSignal:
    def __init__(self, settings: RangeAverageCrossStrategyConfig) -> None:
        self.large_high=RangeAverage(settings.average_kind,settings.large_length)
        self.large_low=RangeAverage(settings.average_kind,settings.large_length)
        self.small_high=RangeAverage(settings.average_kind,settings.small_length)
        self.small_low=RangeAverage(settings.average_kind,settings.small_length)
        self.previous_long: float | None=None
        self.previous_short: float | None=None

    def update(self, high: float, low: float, volume: float) -> tuple[int,bool,bool]:
        """返回（开仓方向，平多，平空）；只在整个小带穿过大带边缘时触发。"""
        large_high,large_low=self.large_high.update(high,volume),self.large_low.update(low,volume)
        small_high,small_low=self.small_high.update(high,volume),self.small_low.update(low,volume)
        old_long,old_short=self.previous_long,self.previous_short
        self.previous_long=None if small_low is None or large_high is None else small_low-large_high
        self.previous_short=None if small_high is None or large_low is None else small_high-large_low
        long=old_long is not None and self.previous_long is not None and old_long<=0<self.previous_long
        short=old_short is not None and self.previous_short is not None and old_short>=0>self.previous_short
        return int(long)-int(short),short,long


class RangeAverageCrossStrategy(Strategy):
    def __init__(self, config: RangeAverageCrossStrategyConfig) -> None:
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        if config.average_kind not in ['EMA', 'SMA', 'SSMA', 'WMA', 'VWMA', 'RMA', 'DEMA', 'TEMA']:
            raise ValueError("Unknown moving-average type")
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
        direction, close_long, close_short = self._signal.update(float(bar.high),float(bar.low),float(bar.volume))
        if not allow_orders or self.instrument is None:
            return
        if direction != self._blocked_direction:
            self._blocked_direction = 0

        instrument_id = self.config.instrument_id
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        working = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        stop_hit = any(self._stop_hit(position, price) for position in positions)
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
        if self._exit_latched:
            if self._reversal is not None and bar.ts_event - self._reversal_ts > self.config.bar_type.spec.timedelta.value:
                self._reversal = None
            if working or inflight:
                # 部分成交后先撤未成交入场，终结后根据真实仓位提交只减仓订单。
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
            self._clear_exit()

        if positions or working or inflight:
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
        self._reversal = None
        self._clear_exit()
        self._blocked_direction = 1 if side == OrderSide.BUY else -1
        self._submit_entry(self._last_price, side)

    def _clear_exit(self) -> None:
        self._reversal = None
        self._exit_latched = False
        self._close_requested = False
        self._cancel_requested.clear()

    def _submit_entry(self, price: float, side: OrderSide) -> None:
        instrument = self.instrument
        assert instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            # 原始定量为固定基础资产单位。将其折成共享函数的名义额倍率，
            # 超过当前权益上限时由共享定量拒绝，保留原单位而不静默截断。
            budget = snapshot.current_equity * float(self.config.leverage)
            size_multiplier = (
                float(self.config.entry_base_quantity) * price / budget if budget > 0 else 1.0
            )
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
        self._signal = RangeAverageCrossSignal(self.config)
        self._last_bar_ns = -1
        self._reversal_ts = -1
        self._blocked_direction = 0
        self._last_price = 0.0
        self._reversal = None
        self._cancel_requested = set()
        self._clear_exit()
