from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class EmaState:
    """Calculate a Pine-style EMA seeded by a simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, price: float) -> float | None:
        if self.value is None:
            self._seed.append(price)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * price + (1.0 - alpha) * self.value
        return self.value


class AtrState:
    """Calculate Wilder ATR with the first value seeded from period true ranges."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + true_range) / self.period
        return self.value


class PreviousDonchianState:
    """Return channel bounds from completed bars before storing the current bar."""

    def __init__(self, upper_period: int, lower_period: int) -> None:
        self.upper_period = upper_period
        self.lower_period = lower_period
        capacity = max(upper_period, lower_period)
        self._highs: deque[float] = deque(maxlen=capacity)
        self._lows: deque[float] = deque(maxlen=capacity)

    def update(self, high: float, low: float) -> tuple[float, float] | None:
        bounds = None
        if len(self._highs) >= self.upper_period and len(self._lows) >= self.lower_period:
            upper = max(list(self._highs)[-self.upper_period :])
            lower = min(list(self._lows)[-self.lower_period :])
            bounds = (upper, lower)
        self._highs.append(high)
        self._lows.append(low)
        return bounds


def breakout_direction(
    close: float,
    fast_ema: float,
    slow_ema: float,
    upper_channel: float,
    lower_channel: float,
) -> int:
    """Return 1 for long, -1 for short, or 0 for no entry signal."""
    if close > upper_channel and fast_ema > slow_ema:
        return 1
    if close < lower_channel and slow_ema > fast_ema:
        return -1
    return 0


class AdvantageMovingAverageBreakoutTrendFollowingSystemConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 40
    slow_ema_period: PositiveInt = 120
    upper_channel_period: PositiveInt = 50
    lower_channel_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    order_fraction: PositiveFloat = 0.25
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    stop_atr_multiple: PositiveFloat = 4.0
    initial_capital: PositiveFloat = 50_000.0
    max_pyramiding_entries: PositiveInt = 4
    warmup_days: PositiveInt = 6


class AdvantageMovingAverageBreakoutTrendFollowingSystem(Strategy):
    """EMA-filtered Donchian breakout with ATR sizing and aggregate stops.

    The port preserves FMZ strategy 432180 bar logic. Donchian bounds exclude the
    current bar, position size uses fixed source initial capital, and repeated
    breakout signals pyramid up to four entries. A crossover closes the opposing
    position. Each qualifying breakout refreshes the aggregate four-ATR stop.
    """

    def __init__(
        self,
        config: AdvantageMovingAverageBreakoutTrendFollowingSystemConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction * config.max_pyramiding_entries > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_pyramiding_entries must be <= max_total_exposure_fraction")
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = EmaState(int(config.fast_ema_period))
        self._slow = EmaState(int(config.slow_ema_period))
        self._atr = AtrState(int(config.atr_period))
        self._channel = PreviousDonchianState(
            int(config.upper_channel_period),
            int(config.lower_channel_period),
        )
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._active_stop: float | None = None
        self._entry_count = 0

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
            state = self._update_state(data)
            if state is not None:
                self._previous_fast = state[0]
                self._previous_slow = state[1]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._entry_count = 0
            self._active_stop = None

        if self._stop_was_touched(bar, is_long, is_short):
            self._close_position()
            state = self._update_state(bar)
            if state is not None:
                self._previous_fast = state[0]
                self._previous_slow = state[1]
            return

        state = self._update_state(bar)
        if state is None:
            return
        fast, slow, atr, upper, lower = state
        crossed_up = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and fast > slow
            and self._previous_fast <= self._previous_slow
        )
        crossed_down = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and fast < slow
            and self._previous_fast >= self._previous_slow
        )
        self._previous_fast = fast
        self._previous_slow = slow
        if self._has_pending():
            return

        if is_long and crossed_down:
            self._close_position()
            is_long = False
            self._entry_count = 0
            self._active_stop = None
        elif is_short and crossed_up:
            self._close_position()
            is_short = False
            self._entry_count = 0
            self._active_stop = None

        close = bar.close.as_double()
        direction = breakout_direction(close, fast, slow, upper, lower)
        if direction == 1:
            if is_short:
                return
            self._active_stop = close - atr * float(self.config.stop_atr_multiple)
            self._pyramid(OrderSide.BUY, atr, close)
        elif direction == -1:
            if is_long:
                return
            self._active_stop = close + atr * float(self.config.stop_atr_multiple)
            self._pyramid(OrderSide.SELL, atr, close)

    def _update_state(self, bar: Bar) -> tuple[float, float, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        bounds = self._channel.update(high, low)
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        atr = self._atr.update(high, low, close)
        if bounds is None or fast is None or slow is None or atr is None or atr <= 0.0:
            return None
        return fast, slow, atr, bounds[0], bounds[1]

    def _stop_was_touched(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if self._active_stop is None:
            return False
        if is_long:
            return bar.low.as_double() <= self._active_stop
        if is_short:
            return bar.high.as_double() >= self._active_stop
        return False

    def _pyramid(self, side: OrderSide, atr: float, price: float) -> None:
        if self._entry_count >= int(self.config.max_pyramiding_entries):
            return
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_count += 1

    def _quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="advantage-moving-average-breakout-trend-following-system", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="advantage-moving-average-breakout-trend-following-system", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast = EmaState(int(self.config.fast_ema_period))
        self._slow = EmaState(int(self.config.slow_ema_period))
        self._atr = AtrState(int(self.config.atr_period))
        self._channel = PreviousDonchianState(
            int(self.config.upper_channel_period),
            int(self.config.lower_channel_period),
        )
        self._previous_fast = None
        self._previous_slow = None
        self._active_stop = None
        self._entry_count = 0
