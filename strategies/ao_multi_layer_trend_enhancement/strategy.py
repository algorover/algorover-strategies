from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class PineSma:
    """Calculate a fixed-window average with Pine-compatible initialization."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self.value = sum(self._values) / self.period if len(self._values) == self.period else None
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class PineEma:
    """Calculate an EMA seeded by the first complete simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class PineSmma:
    """Calculate the source SMMA seeded by a complete simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


def pivot_high(window: deque[float]) -> float | None:
    """Return the centered two-left, two-right pivot high when confirmed."""
    if len(window) != 5:
        return None
    center = window[2]
    return center if center == max(window) else None


def pivot_low(window: deque[float]) -> float | None:
    """Return the centered two-left, two-right pivot low when confirmed."""
    if len(window) != 5:
        return None
    center = window[2]
    return center if center == min(window) else None


def ao_saucer_signal(
    *,
    ao: float | None,
    previous_ao: float | None,
    second_previous_ao: float | None,
    trend: int,
    close: float,
    ema: float | None,
) -> bool:
    """Return the source's positive AO saucer long signal."""
    if ao is None or previous_ao is None or second_previous_ao is None or ema is None:
        return False
    return (
        ao > previous_ao
        and previous_ao < second_previous_ao
        and ao > 0.0
        and previous_ao > 0.0
        and second_previous_ao > 0.0
        and trend == 1
        and close > ema
    )


@dataclass(frozen=True)
class SourceDecision:
    """Describe source actions as entry activation, close, and cancellation flags."""

    entry_activation: float | None
    close_all: bool
    cancel_entries: bool
    signal_number: int


class SourceState:
    """Reproduce the Pine fractal, Alligator, AO, and layer-count state machine."""

    def __init__(self, ema_length: int, max_layers: int) -> None:
        self.max_layers = max_layers
        self.ema = PineEma(ema_length)
        self.smma = PineSmma(8)
        self.ao_fast = PineSma(5)
        self.ao_slow = PineSma(34)
        self.highs: deque[float] = deque(maxlen=5)
        self.lows: deque[float] = deque(maxlen=5)
        self.teeth_history: deque[float | None] = deque(maxlen=6)
        self.ao_history: deque[float] = deque(maxlen=3)
        self.trend = 0
        self.up_fractal_level: float | None = None
        self.down_fractal_level: float | None = None
        self.up_activation: float | None = None
        self.down_activation: float | None = None
        self.saucer_activation: float | None = None
        self.signals_in_row = 0
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_up_activation: float | None = None
        self.previous_down_activation: float | None = None
        self.previous_saucer_signal = False

    @staticmethod
    def _cross_over(
        current: float,
        level: float | None,
        previous: float | None,
        previous_level: float | None,
    ) -> bool:
        return (
            level is not None
            and previous is not None
            and previous_level is not None
            and current > level
            and previous <= previous_level
        )

    @staticmethod
    def _cross_under(
        current: float,
        level: float | None,
        previous: float | None,
        previous_level: float | None,
    ) -> bool:
        return (
            level is not None
            and previous is not None
            and previous_level is not None
            and current < level
            and previous >= previous_level
        )

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        entry_filled: bool = False,
    ) -> SourceDecision:
        """Advance one completed source bar and return its executable actions."""
        previous_trend = self.trend
        high_cross = self._cross_over(
            high,
            self.up_activation,
            self.previous_high,
            self.previous_up_activation,
        )
        low_cross = self._cross_under(
            low,
            self.down_activation,
            self.previous_low,
            self.previous_down_activation,
        )

        midpoint = (high + low) / 2.0
        smma = self.smma.update(midpoint)
        self.teeth_history.append(smma)
        teeth = self.teeth_history[0] if len(self.teeth_history) == 6 else None

        self.highs.append(high)
        self.lows.append(low)
        confirmed_high = pivot_high(self.highs)
        confirmed_low = pivot_low(self.lows)
        if confirmed_high is not None:
            self.up_fractal_level = confirmed_high
        if confirmed_low is not None:
            self.down_fractal_level = confirmed_low

        if teeth is not None and self.up_fractal_level is not None and self.up_fractal_level > teeth:
            self.up_activation = self.up_fractal_level
        if high_cross:
            self.trend = 1
            self.up_activation = None
            self.down_activation = self.down_fractal_level

        if teeth is not None and self.down_fractal_level is not None and self.down_fractal_level < teeth:
            self.down_activation = self.down_fractal_level
        if low_cross:
            self.trend = -1
            self.down_activation = None
            self.up_activation = self.up_fractal_level

        if self.trend == 1:
            self.up_activation = None
        if self.trend == -1:
            self.down_activation = None

        ema = self.ema.update(close)
        fast = self.ao_fast.update(midpoint)
        slow = self.ao_slow.update(midpoint)
        ao = fast - slow if fast is not None and slow is not None else None
        previous_ao = self.ao_history[-1] if self.ao_history else None
        second_previous_ao = self.ao_history[-2] if len(self.ao_history) >= 2 else None
        diff = ao - previous_ao if ao is not None and previous_ao is not None else None
        saucer_signal = ao_saucer_signal(
            ao=ao,
            previous_ao=previous_ao,
            second_previous_ao=second_previous_ao,
            trend=self.trend,
            close=close,
            ema=ema,
        )

        previous_saucer_activation = self.saucer_activation
        current_activation = high if saucer_signal else previous_saucer_activation
        if (
            previous_saucer_activation is not None
            and high < previous_saucer_activation
            and diff is not None
            and diff > 0.0
        ):
            current_activation = high
            saucer_signal = True
        if (
            previous_saucer_activation is not None
            and high > previous_saucer_activation
            and current_activation is not None
        ) or (diff is not None and diff < 0.0):
            current_activation = None
        self.saucer_activation = current_activation

        if saucer_signal and not self.previous_saucer_signal:
            self.signals_in_row += 1
        if (
            previous_saucer_activation is not None
            and diff is not None
            and diff < 0.0
            and current_activation is None
            and not entry_filled
        ):
            self.signals_in_row -= 1
        if self.trend == -1 and previous_trend == 1:
            self.signals_in_row = 0

        self.signals_in_row = max(0, self.signals_in_row)
        if ao is not None:
            self.ao_history.append(ao)
        self.previous_high = high
        self.previous_low = low
        self.previous_up_activation = self.up_activation
        self.previous_down_activation = self.down_activation
        self.previous_saucer_signal = saucer_signal

        signal_number = self.signals_in_row
        entry_activation = (
            current_activation if 1 <= signal_number <= self.max_layers else None
        )
        return SourceDecision(
            entry_activation=entry_activation,
            close_all=previous_trend == 1 and self.trend == -1,
            cancel_entries=diff is not None and diff < 0.0,
            signal_number=signal_number,
        )

    def reset(self) -> None:
        ema_length = self.ema.period
        max_layers = self.max_layers
        self.__init__(ema_length, max_layers)


class AoMultiLayerTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 474035."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 100
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    max_layers: PositiveInt = 5
    warmup_days: PositiveInt = 105
    trade_start_ns: PositiveInt = 1


class AoMultiLayerTrendStrategy(Strategy):
    """Daily long-only strategy with five AO-triggered equity layers."""

    def __init__(self, config: AoMultiLayerTrendConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.source = SourceState(config.ema_length, config.max_layers)
        self._entry_filled_since_bar = False
        self._entry_order_active = False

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
        decision = self.source.update(
            high=high,
            low=low,
            close=close,
            entry_filled=self._entry_filled_since_bar,
        )
        self._entry_filled_since_bar = False
        if not allow_orders:
            return

        if decision.cancel_entries or decision.close_all:
            self.cancel_all_orders(self.config.instrument_id)
            self._entry_order_active = False
        if decision.close_all:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if decision.entry_activation is not None:
            if self._entry_order_active:
                # Pine replaces the pending entry with the latest activation level.
                self.cancel_all_orders(self.config.instrument_id)
            self._submit_stop_entry(decision.entry_activation, close)

    def _allocation_quantity(self, close: float):
        """Return one layer sized from total quote balance and the current close."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=close, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=close, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ao-multi-layer-trend-enhancement", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="ao-multi-layer-trend-enhancement", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def _submit_stop_entry(self, activation: float, close: float) -> None:
        """Submit the source stop one tick above the current saucer activation."""
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        try:
            quantity = self._allocation_quantity(close)
            if quantity is None:
                self._entry_order_active = False
                return
            trigger_price = self.instrument.make_price(activation + tick_size)
        except ValueError as exc:
            self.log.warning(f"Cannot create entry order: {exc}")
            self._entry_order_active = False
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            trigger_price=trigger_price,
        )
        self.submit_order(order)
        self._entry_order_active = True

    def on_order_filled(self, event) -> None:
        """Record a completed long layer for Pine's cancellation bookkeeping."""
        if event.instrument_id == self.config.instrument_id and event.order_side == OrderSide.BUY:
            self._entry_filled_since_bar = True
            self._entry_order_active = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.source.reset()
        self._entry_filled_since_bar = False
        self._entry_order_active = False
