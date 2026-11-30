from __future__ import annotations

import math
from collections import deque
from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def ema_position(
    *,
    high: float,
    previous_high: float,
    low: float,
    previous_low: float,
    previous_close: float,
    ema: float,
    previous_position: int,
) -> int:
    """Return the persistent direction from the original 2/20 EMA rule."""
    highest = max(high, previous_high)
    lowest = min(low, previous_low)
    selected = lowest if lowest > ema or highest < ema else highest
    if selected > previous_close:
        return -1
    if selected < previous_close:
        return 1
    return previous_position


class BandpassFilter:
    """Maintain the recursive bandpass value and its persistent zone direction."""

    def __init__(
        self,
        length: int,
        delta: float,
        sell_zone: float,
        buy_zone: float,
    ) -> None:
        beta = math.cos(3.14 * (360.0 / length) / 180.0)
        gamma = 1.0 / math.cos(3.14 * (720.0 * delta / length) / 180.0)
        self.alpha = gamma - math.sqrt(max(gamma * gamma - 1.0, 0.0))
        self.beta = beta
        self.sell_zone = sell_zone
        self.buy_zone = buy_zone
        self.prices: deque[float] = deque(maxlen=3)
        self.values: deque[float] = deque((0.0, 0.0), maxlen=2)
        self.position = 0

    @property
    def value(self) -> float:
        return self.values[-1]

    @property
    def initialized(self) -> bool:
        return len(self.prices) == 3

    def update_raw(self, price: float) -> None:
        self.prices.append(price)
        if len(self.prices) < 3:
            return

        previous_value = self.values[-1]
        second_previous_value = self.values[-2]
        value = (
            0.5 * (1.0 - self.alpha) * (self.prices[-1] - self.prices[-3])
            + self.beta * (1.0 + self.alpha) * previous_value
            - self.alpha * second_previous_value
        )
        self.values.append(value)
        if value > self.sell_zone:
            self.position = 1
        elif value <= self.buy_zone:
            self.position = -1

    def reset(self) -> None:
        self.prices.clear()
        self.values.clear()
        self.values.extend((0.0, 0.0))
        self.position = 0


def combined_signal(ema_direction: int, bandpass_direction: int, reverse: bool) -> int:
    """Return 1, -1, or 0 after matching both persistent source signals."""
    signal = ema_direction if ema_direction == bandpass_direction else 0
    return -signal if reverse else signal


class ComboEmaBandpassConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the combined EMA and recursive bandpass strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    bpf_length: PositiveInt = 20
    delta: float = 0.5
    sell_zone: float = 5.0
    buy_zone: float = -5.0
    reverse: bool = False
    start_day: PositiveInt = 1
    start_month: PositiveInt = 1
    start_year: PositiveInt = 2005
    warmup_days: PositiveInt = 7


class ComboEmaBandpass(Strategy):
    """Faithful bar-based migration of FMZ strategy 362638."""

    def __init__(self, config: ComboEmaBandpassConfig) -> None:
        super().__init__(config)
        if config.start_day > 31:
            raise ValueError("The start day must be between 1 and 31")
        if config.start_month > 12:
            raise ValueError("The start month must be between 1 and 12")
        try:
            start = datetime(
                config.start_year,
                config.start_month,
                config.start_day,
                tzinfo=UTC,
            )
        except ValueError as exc:
            raise ValueError("The configured start date is invalid") from exc

        self.start_ns = int(start.timestamp() * 1_000_000_000)
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_length)
        self.bandpass = BandpassFilter(
            config.bpf_length,
            config.delta,
            config.sell_zone,
            config.buy_zone,
        )
        self.bars: deque[Bar] = deque(maxlen=2)
        self.ema_direction = 0
        self._rejected_signal: int | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_state(bar)
        if not self._ready():
            return

        signal = 0
        if bar.ts_event > self.start_ns:
            signal = combined_signal(
                self.ema_direction,
                self.bandpass.position,
                self.config.reverse,
            )
        if signal != self._rejected_signal:
            self._rejected_signal = None
        self._apply_signal(signal, bar.close.as_double())

    def _update_state(self, bar: Bar) -> None:
        previous_bar = self.bars[-1] if self.bars else None
        self.bars.append(bar)
        self.ema.update_raw(bar.close.as_double())
        self.bandpass.update_raw((bar.high.as_double() + bar.low.as_double()) / 2.0)
        if previous_bar is None:
            return
        self.ema_direction = ema_position(
            high=bar.high.as_double(),
            previous_high=previous_bar.high.as_double(),
            low=bar.low.as_double(),
            previous_low=previous_bar.low.as_double(),
            previous_close=previous_bar.close.as_double(),
            ema=self.ema.value,
            previous_position=self.ema_direction,
        )

    def _ready(self) -> bool:
        return self.ema.initialized and self.bandpass.initialized

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _apply_signal(self, signal: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL if signal == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            opposite = (signal == 1 and is_short) or (signal == -1 and is_long)
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal == 1 and is_long or signal == -1 and is_short:
            return
        if is_long or is_short:
            # 先用实际持仓平仓；只能在后续真实空仓且无在途单时开反向。
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._rejected_signal != signal:
            submitted = self._enter(side, price)
            if submitted is False:
                # 共享 sizing 的确定性拒绝不应在持续方向内逐 bar 自动重试。
                self._rejected_signal = signal

    def _enter(self, side: OrderSide, price: float) -> bool | None:
        try:
            quantity = self._qty(price)
        except RuntimeError:
            # 暂时无法取得 Runtime 快照时禁止下单，但不锁住持续信号。
            return None
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _qty(self, price: float):
        """按当前权益及已有/预留敞口计算开仓量，失败时保持减仓路径可用。"""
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
                strategy_slug="combo-2-20-ema-bandpass-filter", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-2-20-ema-bandpass-filter",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(),
                     "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.bandpass.reset()
        self.bars.clear()
        self.ema_direction = 0
        self._rejected_signal = None
