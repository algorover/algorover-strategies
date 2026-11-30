from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


PositionSide = Literal[-1, 0, 1]


class RollingSma:
    """Calculate a Pine-style SMA that remains unavailable across missing values."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._values: deque[float | None] = deque(maxlen=period)

    def update(self, value: float | None) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period or any(item is None for item in self._values):
            return None
        return sum(item for item in self._values if item is not None) / self.period

    def reset(self) -> None:
        self._values.clear()


class WilderAtr:
    """Calculate true range with the SMA seed and Wilder updates used by Pine ATR."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


def reversal_transition(
    previous_side: PositionSide,
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
) -> PositionSide:
    """Return the persistent 123 reversal state after one fully formed bar."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast < slow
        and fast > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast > slow
        and fast < level
    ):
        return -1
    return previous_side


def trailing_stop_transition(
    previous_side: PositionSide,
    previous_close: float,
    close: float,
    previous_stop: float,
    loss: float,
) -> tuple[PositionSide, float]:
    """Return the persistent ATR state and recursive stop for the current bar."""
    if close > previous_stop and previous_close > previous_stop:
        stop = max(previous_stop, close - loss)
    elif close < previous_stop and previous_close < previous_stop:
        stop = min(previous_stop, close + loss)
    elif close > previous_stop:
        stop = close - loss
    else:
        stop = close + loss

    if previous_close < previous_stop and close > stop:
        return 1, stop
    if previous_close > previous_stop and close < stop:
        return -1, stop
    return previous_side, stop


def combine_positions(
    reversal_side: PositionSide,
    trailing_side: PositionSide,
    reverse: bool,
) -> PositionSide:
    """Return a position only when both persistent source states agree."""
    combined: PositionSide = reversal_side if reversal_side == trailing_side else 0
    if reverse:
        return -combined  # type: ignore[return-value]
    return combined


class ComboSignalEngine:
    """Maintain the two source indicators and their persistent position states."""

    def __init__(
        self,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        atr_period: int,
        atr_multiplier: float,
        reverse: bool,
    ) -> None:
        self.length = length
        self.level = level
        self.atr_multiplier = atr_multiplier
        self.reverse = reverse
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=3)
        self._fast_sma = RollingSma(k_smoothing)
        self._slow_sma = RollingSma(d_length)
        self._atr = WilderAtr(atr_period)
        self._reversal_side: PositionSide = 0
        self._trailing_side: PositionSide = 0
        self._trailing_stop: float | None = None

    def update(self, high: float, low: float, close: float) -> PositionSide:
        previous_close = self._closes[-1] if self._closes else None
        self._highs.append(high)
        self._lows.append(low)
        raw_stochastic: float | None = None
        if len(self._highs) == self.length:
            highest = max(self._highs)
            lowest = min(self._lows)
            if highest != lowest:
                raw_stochastic = 100.0 * (close - lowest) / (highest - lowest)
        fast = self._fast_sma.update(raw_stochastic)
        slow = self._slow_sma.update(fast)

        atr = self._atr.update(high, low, close)
        if previous_close is not None and atr is not None:
            previous_stop = self._trailing_stop if self._trailing_stop is not None else 0.0
            self._trailing_side, self._trailing_stop = trailing_stop_transition(
                self._trailing_side,
                previous_close,
                close,
                previous_stop,
                self.atr_multiplier * atr,
            )

        if len(self._closes) >= 2 and fast is not None and slow is not None:
            self._reversal_side = reversal_transition(
                self._reversal_side,
                self._closes[-2],
                self._closes[-1],
                close,
                fast,
                slow,
                self.level,
            )
        self._closes.append(close)
        return combine_positions(self._reversal_side, self._trailing_side, self.reverse)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._fast_sma.reset()
        self._slow_sma.reset()
        self._atr.reset()
        self._reversal_side = 0
        self._trailing_side = 0
        self._trailing_stop = None


class ComboReversalAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 440062."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    atr_period: PositiveInt = 5
    atr_multiplier: PositiveFloat = 3.5
    reverse: bool = False
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1


class ComboReversalAtrStrategy(Strategy):
    """Trade the hourly 123 reversal and ATR-stop agreement from FMZ 440062."""

    def __init__(self, config: ComboReversalAtrConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signals = ComboSignalEngine(
            length=config.length,
            k_smoothing=config.k_smoothing,
            d_length=config.d_length,
            level=float(config.level),
            atr_period=config.atr_period,
            atr_multiplier=float(config.atr_multiplier),
            reverse=config.reverse,
        )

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
        close = bar.close.as_double()
        target_side = self.signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        if not allow_orders:
            return
        current_side = self._current_side()
        pending = list(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id))
        pending += list(self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))
        pending = list({id(order): order for order in pending}.values())
        for order in pending:
            if order.is_reduce_only:
                continue
            # 归零、变向或真实仓位已建立时，旧增仓单不能继续等待成交。
            stale = target_side == 0 or order.side != (OrderSide.BUY if target_side == 1 else OrderSide.SELL) or current_side != 0
            if stale and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)
        if pending:
            return  # 撤单和 reduce-only 退出都必须先确认终态。
        if target_side == current_side:
            return
        if current_side != 0:
            # 持仓退出只依赖真实仓位；快照不可用时仍须执行 reduce-only 风险退出。
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if target_side == 0 or self._has_pending_orders(close):
            return
        quantity = self._target_quantity(close)
        self._submit_market_order(target_side, quantity)

    def _has_pending_orders(self, price: float) -> bool:
        """开仓前同时检查未完成订单和共享快照中的保留开仓敞口。"""
        if (
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        ):
            return True
        try:
            _, _, reserved = sizing_snapshot(self, price)
        except RuntimeError:
            # 快照不可用时阻断增仓，交由 Runtime 的硬门禁报告原因。
            return True
        return reserved > 0.0

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _target_quantity(self, close: float):
        """按当前权益与 gross/reserved 敞口计算单次开仓数量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=close,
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
                quantity=quantity.as_double(),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="combo-123-reversal-atr-trailing-stop", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="combo-123-reversal-atr-trailing-stop", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
            "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure,
        })
        return quantity

    def _submit_market_order(self, target: PositionSide, quantity) -> None:
        """提交已通过共享舍入和最小订单校验的开仓单。"""
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
