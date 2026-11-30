from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


def _weighted_average(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    denominator = period * (period + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, 1)) / denominator


class _MovingAverage:
    """Maintain one Pine-compatible moving-average stream.

    ``update`` returns ``None`` until the requested source window is available.
    The HMA implementation also retains the intermediate WMA difference stream.
    """

    def __init__(self, mode: str, period: int) -> None:
        self.mode = mode.upper()
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.volumes: deque[float] = deque(maxlen=period)
        self.differences: deque[float] = deque(maxlen=max(1, int(sqrt(period))))
        self.recursive_value: float | None = None

    def update(self, close: float, volume: float) -> float | None:
        self.values.append(close)
        self.volumes.append(volume)
        values = list(self.values)
        if self.mode == "EMA":
            alpha = 2.0 / (self.period + 1.0)
            self.recursive_value = (
                close
                if self.recursive_value is None
                else alpha * close + (1.0 - alpha) * self.recursive_value
            )
            return self.recursive_value
        if len(values) < self.period:
            return None
        if self.mode == "SMA":
            return sum(values) / self.period
        if self.mode == "WMA":
            return _weighted_average(values, self.period)
        if self.mode == "VWMA":
            volume_sum = sum(self.volumes)
            if volume_sum == 0:
                return None
            return sum(v * q for v, q in zip(values, self.volumes)) / volume_sum
        if self.mode == "HMA":
            half = max(1, self.period // 2)
            half_wma = _weighted_average(values, half)
            full_wma = _weighted_average(values, self.period)
            assert half_wma is not None and full_wma is not None
            self.differences.append(2.0 * half_wma - full_wma)
            return _weighted_average(list(self.differences), self.differences.maxlen or 1)
        alpha = 1.0 / self.period
        if self.recursive_value is None:
            self.recursive_value = sum(values) / self.period
        else:
            self.recursive_value = alpha * close + (1.0 - alpha) * self.recursive_value
        return self.recursive_value

    def reset(self) -> None:
        self.values.clear()
        self.volumes.clear()
        self.differences.clear()
        self.recursive_value = None


def _touch_price(
    averages: list[float],
    *,
    low: float,
    high: float,
    trend: str | None,
) -> float | None:
    """Return the deeper MA touched by the bar, matching the Pine branch order."""
    if trend == "UPTREND":
        price = low
        for upper, lower in zip(averages, averages[1:]):
            if price <= upper and price >= lower:
                return lower
    elif trend == "DOWNTREND":
        price = high
        for lower, upper in zip(averages, averages[1:]):
            if price >= lower and price <= upper:
                return upper
    return None


def _signal_state(
    averages: list[float],
    *,
    high: float,
    low: float,
    close: float,
    previous_high: float | None,
    previous_low: float | None,
    previous_up_touch: float | None,
    previous_down_touch: float | None,
) -> dict[str, float | bool | None]:
    """Calculate one bar's trend, touch state, and directional entry signals."""
    mean = sum(averages) / len(averages)
    short_above = averages[0] > averages[1] > averages[2] > averages[3]
    short_below = averages[0] < averages[1] < averages[2] < averages[3]
    middle_above = averages[4] > averages[5] > averages[6] > averages[7]
    middle_below = averages[4] < averages[5] < averages[6] < averages[7]
    uptrend = close > mean and middle_above
    downtrend = close < mean and middle_below
    up_touch = _touch_price(
        averages,
        low=low,
        high=high,
        trend="UPTREND" if uptrend else None,
    )
    down_touch = _touch_price(
        averages,
        low=low,
        high=high,
        trend="DOWNTREND" if downtrend else None,
    )
    higher_high = previous_high is not None and high > previous_high
    lower_low = previous_low is not None and low < previous_low
    return {
        "long_signal": uptrend and higher_high and previous_up_touch is not None,
        "short_signal": downtrend and lower_low and previous_down_touch is not None,
        "previous_up_touch": previous_up_touch,
        "previous_down_touch": previous_down_touch,
        "up_touch": up_touch,
        "down_touch": down_touch,
        "higher_high": higher_high,
        "lower_low": lower_low,
        "short_above": short_above,
        "short_below": short_below,
        "close_above_mean": close > mean,
        "close_below_mean": close < mean,
    }


class ComprehensiveAutomatedTradingMovingAverageRainbowStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_type: str = "EMA"
    ma_length_1: PositiveInt = 3
    ma_length_2: PositiveInt = 5
    ma_length_3: PositiveInt = 8
    ma_length_4: PositiveInt = 13
    ma_length_5: PositiveInt = 20
    ma_length_6: PositiveInt = 25
    ma_length_7: PositiveInt = 30
    ma_length_8: PositiveInt = 35
    ma_length_9: PositiveInt = 40
    ma_length_10: PositiveInt = 45
    ma_length_11: PositiveInt = 50
    ma_length_12: PositiveInt = 55
    target_factor: PositiveFloat = 1.6
    verify_turnover_trend: bool = True
    verify_turnover_signal: bool = False
    verify_turnover_signal_price_exit: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    warmup_days: PositiveInt = 3


class ComprehensiveAutomatedTradingMovingAverageRainbowStrategy(Strategy):
    """Hourly twelve-MA rainbow with touch entries and fixed brackets.

    The source enters long after an uptrend MA touch and a higher high, and enters
    short after the mirrored downtrend pattern. Stops use the prior touch MA and
    targets use ``target_factor`` times the entry-to-stop distance. The default
    turnover-trend option replaces a profitable bracket target with the best
    high or low observed since entry after the four fastest MAs reverse.
    """

    _MA_TYPES = {"EMA", "SMA", "RMA", "WMA", "HMA", "VWMA"}

    def __init__(
        self,
        config: ComprehensiveAutomatedTradingMovingAverageRainbowStrategyConfig,
    ) -> None:
        super().__init__(config)
        mode = config.ma_type.upper()
        if mode not in self._MA_TYPES:
            raise ValueError(f"Unsupported moving average type: {config.ma_type}")
        lengths = [
            int(config.ma_length_1),
            int(config.ma_length_2),
            int(config.ma_length_3),
            int(config.ma_length_4),
            int(config.ma_length_5),
            int(config.ma_length_6),
            int(config.ma_length_7),
            int(config.ma_length_8),
            int(config.ma_length_9),
            int(config.ma_length_10),
            int(config.ma_length_11),
            int(config.ma_length_12),
        ]
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._averages = [_MovingAverage(mode, length) for length in lengths]
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_up_touch: float | None = None
        self._previous_down_touch: float | None = None
        self._entry_price: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._highest_high: float | None = None
        self._lowest_low: float | None = None
        self._exit_requested = False
        self._pending_target_side: OrderSide | None = None
        self._pending_entry_state: dict[str, float | bool | None] | None = None
        self._sizing_blocked_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        pending = self._pending_orders()

        # 已建立的固定括号先于新信号；退出意图和保护价留到真实 flat。
        if is_long and ((self._stop_price is not None and low <= self._stop_price)
                        or (self._target_price is not None and high >= self._target_price)):
            self._exit_requested = True
        elif is_short and ((self._stop_price is not None and high >= self._stop_price)
                          or (self._target_price is not None and low <= self._target_price)):
            self._exit_requested = True
        if self._exit_requested:
            self._pending_target_side = None
            self._pending_entry_state = None
            for order in pending:
                if order.is_reduce_only:
                    continue
                if (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                    self.cancel_order(order)
            if pending:
                return
            if is_long or is_short:
                self._exit_position()
                return
            self._clear_position_state()
            self._exit_requested = False
            return

        if state is not None:
            # 被拒的同向信号必须先消退，才能作为新事件再次计算开仓量。
            if ((self._sizing_blocked_side == OrderSide.BUY and not state["long_signal"])
                    or (self._sizing_blocked_side == OrderSide.SELL and not state["short_signal"])):
                self._sizing_blocked_side = None
            if (is_short and bool(state["long_signal"])
                    and self._sizing_blocked_side != OrderSide.BUY
                    and self._turnover_exit_allowed(close, short=True)):
                self._pending_target_side, self._pending_entry_state = OrderSide.BUY, state
            elif (is_long and bool(state["short_signal"])
                  and self._sizing_blocked_side != OrderSide.SELL
                  and self._turnover_exit_allowed(close, short=False)):
                self._pending_target_side, self._pending_entry_state = OrderSide.SELL, state
            elif not is_long and not is_short:
                if bool(state["long_signal"]) and self._sizing_blocked_side != OrderSide.BUY:
                    self._pending_target_side, self._pending_entry_state = OrderSide.BUY, state
                elif bool(state["short_signal"]) and self._sizing_blocked_side != OrderSide.SELL:
                    self._pending_target_side, self._pending_entry_state = OrderSide.SELL, state
        target_side = self._pending_target_side
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = (target_side is None or order.side != target_side
                     or (target_side == OrderSide.BUY and is_short)
                     or (target_side == OrderSide.SELL and is_long))
            if stale and (order.is_open or order.is_inflight or order.is_active_local) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if target_side is not None:
            if (target_side == OrderSide.BUY and is_long) or (target_side == OrderSide.SELL and is_short):
                self._pending_target_side = None
                self._pending_entry_state = None
                return
            if is_long or is_short:
                self._exit_position()
                return
            self._clear_position_state()
            if self._pending_entry_state is not None:
                if self._enter(target_side, close, self._pending_entry_state) is False:
                    self._pending_target_side = None
                    self._pending_entry_state = None
                    self._sizing_blocked_side = target_side
            return
        if not is_long and not is_short:
            self._clear_position_state()
        elif state is not None:
            self._update_turnover_target(is_long, is_short, high, low, state)

    def _pending_orders(self) -> list:
        orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _advance(self, bar: Bar) -> dict[str, float | bool | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        values = [average.update(close, volume) for average in self._averages]
        state = None
        if all(value is not None for value in values):
            state = _signal_state(
                [float(value) for value in values if value is not None],
                high=high,
                low=low,
                close=close,
                previous_high=self._previous_high,
                previous_low=self._previous_low,
                previous_up_touch=self._previous_up_touch,
                previous_down_touch=self._previous_down_touch,
            )
            self._previous_up_touch = state["up_touch"]  # type: ignore[assignment]
            self._previous_down_touch = state["down_touch"]  # type: ignore[assignment]
        self._previous_high = high
        self._previous_low = low
        return state

    def _turnover_exit_allowed(self, close: float, *, short: bool) -> bool:
        if not self.config.verify_turnover_signal:
            return False
        if not self.config.verify_turnover_signal_price_exit or self._entry_price is None:
            return True
        return close < self._entry_price if short else close > self._entry_price

    def _enter(
        self,
        side: OrderSide,
        close: float,
        state: dict[str, float | bool | None],
    ) -> bool | None:
        touch = (
            state["previous_up_touch"]
            if side == OrderSide.BUY
            else state["previous_down_touch"]
        )
        if touch is None:
            return None
        touch = float(touch)
        if side == OrderSide.BUY and bool(state["lower_low"]):
            current_touch = state["up_touch"]
            touch = (
                float(current_touch)
                if current_touch is not None
                else (touch + float(self._previous_low or close)) / 2.0
            )
        elif side == OrderSide.SELL and bool(state["higher_high"]):
            current_touch = state["down_touch"]
            touch = (
                float(current_touch)
                if current_touch is not None
                else (touch + float(self._previous_high or close)) / 2.0
            )
        target = (
            close + abs(close - touch) * float(self.config.target_factor)
            if side == OrderSide.BUY
            else close - abs(close - touch) * float(self.config.target_factor)
        )
        if touch <= 0 or target <= 0:
            return None
        quantity = self._quantity(close)
        if quantity is None:
            return False
        self._entry_price = close
        self._stop_price = touch
        self._target_price = target
        self._highest_high = None
        self._lowest_low = None
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _update_turnover_target(
        self,
        is_long: bool,
        is_short: bool,
        high: float,
        low: float,
        state: dict[str, float | bool | None],
    ) -> None:
        if not self.config.verify_turnover_trend or self._entry_price is None:
            return
        if is_long:
            self._highest_high = high if self._highest_high is None else max(self._highest_high, high)
            if (
                bool(state["short_below"])
                and bool(state["close_below_mean"])
                and self._highest_high > self._entry_price
            ):
                self._target_price = self._highest_high
        elif is_short:
            self._lowest_low = low if self._lowest_low is None else min(self._lowest_low, low)
            if (
                bool(state["short_above"])
                and bool(state["close_above_mean"])
                and self._lowest_low < self._entry_price
            ):
                self._target_price = self._lowest_low

    def _quantity(self, price: float):
        """按当前权益、持仓和未完成开仓单预留计算受管开仓量。"""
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
        # 快照 RuntimeError 保留原异常路径；仅确定性 sizing 拒绝进入 correct_input 锁。
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="comprehensive-automated-trading-moving-average-rainbow-strategy", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="comprehensive-automated-trading-moving-average-rainbow-strategy", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _exit_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _clear_position_state(self) -> None:
        self._entry_price = None
        self._stop_price = None
        self._target_price = None
        self._highest_high = None
        self._lowest_low = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for average in self._averages:
            average.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_up_touch = None
        self._previous_down_touch = None
        self._clear_position_state()
        self._exit_requested = False
        self._pending_target_side = None
        self._pending_entry_state = None
        self._sizing_blocked_side = None
