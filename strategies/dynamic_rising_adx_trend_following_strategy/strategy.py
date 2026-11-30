from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-rising-adx-trend-following-strategy"


class WilderRma:
    """Calculate Pine Script's RMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the current RMA when initialized."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineAdx:
    """Maintain the ADX series used by the source strategy."""

    def __init__(self, adx_period: int, di_period: int = 14) -> None:
        self.true_range = WilderRma(di_period)
        self.plus_movement = WilderRma(di_period)
        self.minus_movement = WilderRma(di_period)
        self.adx = WilderRma(adx_period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ADX after both Wilder smoothing windows are initialized."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        denominator = smoothed_range if smoothed_range != 0.0 else 1.0
        plus_di = 100.0 * smoothed_plus / denominator
        minus_di = 100.0 * smoothed_minus / denominator
        directional_sum = plus_di + minus_di
        dx_denominator = directional_sum if directional_sum != 0.0 else 1.0
        return self.adx.update(100.0 * abs(plus_di - minus_di) / dx_denominator)


class WeightedMovingAverage:
    """Calculate a fixed-period linearly weighted moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(weight * item for weight, item in enumerate(self.values, start=1)) / self.denominator


class MovingAverage:
    """Calculate one of the four moving-average variants supported by FMZ."""

    def __init__(self, average_type: int, period: int) -> None:
        if average_type not in (1, 2, 3, 4):
            raise ValueError("average_type must be between 1 and 4")
        self.average_type = average_type
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.ema_value: float | None = None
        self.wma = WeightedMovingAverage(period)
        self.half_wma = WeightedMovingAverage(max(1, period // 2))
        self.full_wma = WeightedMovingAverage(period)
        self.hull_wma = WeightedMovingAverage(max(1, round(sqrt(period))))

    def update(self, close: float) -> float | None:
        """Add a close and return the selected average when available."""
        if self.average_type == 1:
            self.values.append(close)
            return sum(self.values) / self.period if len(self.values) == self.period else None
        if self.average_type == 2:
            alpha = 2.0 / (self.period + 1.0)
            self.ema_value = close if self.ema_value is None else alpha * close + (1.0 - alpha) * self.ema_value
            return self.ema_value
        if self.average_type == 3:
            return self.wma.update(close)
        half = self.half_wma.update(close)
        full = self.full_wma.update(close)
        if half is None or full is None:
            return None
        return self.hull_wma.update(2.0 * half - full)


@dataclass(frozen=True)
class SignalState:
    """Return all source entry and exit conditions for one completed bar."""

    enter_long: bool = False
    exit_long: bool = False
    enter_short: bool = False
    exit_short: bool = False


def evaluate_conditions(
    adx_two_bars_ago: float,
    adx_previous: float,
    adx_current: float,
    threshold: float,
    close: float,
    average_1: float,
    average_2: float,
    long_enabled: bool,
    short_enabled: bool,
) -> SignalState:
    """Evaluate the exact ADX turn and dual-average comparisons from Pine."""
    adx_valley = adx_current > adx_previous and adx_previous < adx_two_bars_ago
    adx_peak = adx_current < adx_previous and adx_previous > adx_two_bars_ago
    above_both = close > average_1 and close > average_2
    below_both = close < average_1 and close < average_2
    return SignalState(
        enter_long=long_enabled and adx_current > threshold and adx_valley and above_both,
        exit_long=long_enabled and (adx_peak or below_both),
        enter_short=short_enabled and adx_current > threshold and adx_valley and below_both,
        exit_short=short_enabled and (adx_peak or above_both),
    )


class SignalEngine:
    """Update the source indicators and emit completed-bar conditions."""

    def __init__(
        self,
        adx_length: int,
        threshold: float,
        average_type_1: int,
        average_length_1: int,
        average_type_2: int,
        average_length_2: int,
        long_enabled: bool,
        short_enabled: bool,
    ) -> None:
        self.adx = PineAdx(adx_length)
        self.average_1 = MovingAverage(average_type_1, average_length_1)
        self.average_2 = MovingAverage(average_type_2, average_length_2)
        self.threshold = threshold
        self.long_enabled = long_enabled
        self.short_enabled = short_enabled
        self.adx_values: deque[float] = deque(maxlen=3)

    def update(self, high: float, low: float, close: float) -> SignalState:
        """Return source conditions after updating one completed bar."""
        adx = self.adx.update(high, low, close)
        average_1 = self.average_1.update(close)
        average_2 = self.average_2.update(close)
        if adx is not None:
            self.adx_values.append(adx)
        if len(self.adx_values) < 3 or average_1 is None or average_2 is None:
            return SignalState()
        return evaluate_conditions(
            self.adx_values[0],
            self.adx_values[1],
            self.adx_values[2],
            self.threshold,
            close,
            average_1,
            average_2,
            self.long_enabled,
            self.short_enabled,
        )


class DynamicRisingAdxTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 435020 rising ADX strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 14
    threshold: PositiveFloat = 10.0
    average_type_1: PositiveInt = 2
    average_length_1: PositiveInt = 20
    average_type_2: PositiveInt = 2
    average_length_2: PositiveInt = 20
    long_enabled: bool = True
    short_enabled: bool = True
    warmup_days: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0007336


class DynamicRisingAdxTrendFollowing(Strategy):
    """Faithful bar-based migration of FMZ strategy 435020.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the former fixed one-unit size maps to ``order_fraction``).
    A short-to-long entry closes the short reduce-only first and opens the long only in
    ``on_position_closed`` once flat with no pending orders. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price; stop and signal exits latch (cancel
    open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicRisingAdxTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        self.instrument: Instrument | None = None
        self.signals = self._create_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def _create_signal_engine(self) -> SignalEngine:
        return SignalEngine(
            adx_length=self.config.adx_length,
            threshold=self.config.threshold,
            average_type_1=self.config.average_type_1,
            average_length_1=self.config.average_length_1,
            average_type_2=self.config.average_type_2,
            average_length_2=self.config.average_length_2,
            long_enabled=self.config.long_enabled,
            short_enabled=self.config.short_enabled,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        state = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending_orders():
            return
        close = bar.close.as_double()

        if is_long:
            if state.exit_long:
                self._latch_exit(True)
            return
        if is_short:
            if state.enter_long:
                # Close the short first; open the long only once actually flat.
                self._deferred_entry = ("LONG", close)
                self._close_position()
            elif state.exit_short:
                self._latch_exit(True)
            return
        if state.enter_long:
            self._submit_entry("LONG", close)
        elif state.enter_short:
            self._submit_entry("SHORT", close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(direction, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_signal(self, bar: Bar) -> SignalState:
        """Update indicators from one completed source bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _close_position(self) -> None:
        """Submit the source strategy's full-position close."""
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_entry(self, direction: str, price: float) -> None:
        """Submit one managed-size market entry."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._create_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
