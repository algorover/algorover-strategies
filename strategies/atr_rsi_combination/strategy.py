from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


RsiStatus = Literal[0, 1, 2]
RSI_NONE: RsiStatus = 0
RSI_BUY: RsiStatus = 1
RSI_SELL: RsiStatus = 2


class SourceAtrFilter:
    """Track Wilder ATR values and reproduce the source's ATR filter divisor."""

    def __init__(self, atr_period: int, atrma_period: int) -> None:
        if atr_period <= 0 or atrma_period <= 0:
            raise ValueError("ATR periods must be positive")
        self.atr_period = atr_period
        self.atrma_period = atrma_period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._true_ranges: list[float] = []
        self._values: deque[float] = deque(maxlen=atrma_period)

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.atrma_period

    @property
    def active(self) -> bool:
        if not self.initialized or self.value is None:
            return False
        # The FMZ source intentionally divides this sum by atr_period.
        atrma = sum(self._values) / self.atr_period
        return self.value > atrma

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low if self._previous_close is None else max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        self._previous_close = close
        if self.value is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.atr_period:
                self.value = sum(self._true_ranges) / self.atr_period
                self._values.append(self.value)
            return
        self.value = (
            (self.atr_period - 1) * self.value + true_range
        ) / self.atr_period
        self._values.append(self.value)

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._true_ranges.clear()
        self._values.clear()


def source_rsi_status(rsi: float) -> RsiStatus:
    """Return the source status: 1 below 30, 2 above 70, otherwise 0."""
    if rsi < 30.0:
        return RSI_BUY
    if rsi > 70.0:
        return RSI_SELL
    return RSI_NONE


def source_action(
    *,
    atr_active: bool,
    rsi: float,
    last_status: RsiStatus,
) -> tuple[RsiStatus, RsiStatus]:
    """Return the action and updated latch as ``(action, last_status)``."""
    if not atr_active:
        return RSI_NONE, last_status
    status = source_rsi_status(rsi)
    if status == RSI_NONE or status == last_status:
        return RSI_NONE, last_status
    return status, status


class AtrRsiCombinationStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the numeric defaults from FMZ 345036."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 20
    atr_period: PositiveInt = 14
    atrma_period: PositiveInt = 20
    tick_interval: PositiveInt = 60
    slide_price: PositiveFloat = 0.3
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1


class AtrRsiCombinationStrategy(Strategy):
    """Long-only 15-minute ATR-RSI strategy preserving the source signal latch."""

    def __init__(self, config: AtrRsiCombinationStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.atr_filter = SourceAtrFilter(config.atr_period, config.atrma_period)
        self._last_status: RsiStatus = RSI_NONE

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
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.atr_filter.update(high, low, close)
        if not allow_orders or not self.rsi.initialized or not self.atr_filter.initialized:
            return
        action, self._last_status = source_action(
            atr_active=self.atr_filter.active,
            rsi=self.rsi.value * 100.0,
            last_status=self._last_status,
        )
        if action == RSI_NONE:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if action == RSI_BUY and not self._is_long():
            self._submit_limit(OrderSide.BUY, close + float(self.config.slide_price))
        elif action == RSI_SELL and self._is_long():
            self._submit_limit(
                OrderSide.SELL,
                close - float(self.config.slide_price),
                quantity=self._open_quantity(),
            )

    def _is_long(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_limit(
        self,
        side: OrderSide,
        raw_price: float,
        *,
        quantity: float | None = None,
    ) -> None:
        """Submit a source-style marketable limit with the configured slide."""
        assert self.instrument is not None
        if quantity is None:
            equity, gross, reserved = sizing_snapshot(self, raw_price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, order_fraction=float(self.config.order_fraction), leverage=float(self.config.leverage), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=raw_price)
            raw_quantity = decision.target_notional / raw_price
        else:
            raw_quantity = quantity
        try:
            order_quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            price = self.instrument.make_price(raw_price)
        except ValueError:
            self.log.warning("Order values violate instrument precision")
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=order_quantity,
            price=price,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.atr_filter.reset()
        self._last_status = RSI_NONE
