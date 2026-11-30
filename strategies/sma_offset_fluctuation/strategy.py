from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


@dataclass(frozen=True)
class SmaOffsetSignal:
    """Return the two source decisions calculated for one completed bar."""

    enter_long: bool
    arm_long_exit: bool


class SmaOffsetSignalState:
    """Calculate the source SMAs and decisions from completed daily bars."""

    def __init__(
        self,
        *,
        fast_period: int,
        slow_period: int,
        reference_period: int,
        low_offset: float,
        high_offset: float,
    ) -> None:
        if not 10 <= fast_period <= 50:
            raise ValueError("fast_period must be between 10 and 50")
        if not 55 <= slow_period <= 200:
            raise ValueError("slow_period must be between 55 and 200")
        if not 20 <= reference_period <= 50:
            raise ValueError("reference_period must be between 20 and 50")
        if low_offset < 0.0 or high_offset < 0.0:
            raise ValueError("offsets must be non-negative")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.reference_period = reference_period
        self.low_offset = low_offset
        self.high_offset = high_offset
        self._closes: deque[float] = deque(maxlen=max(slow_period, reference_period, fast_period) + 1)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None

    def update(self, *, low: float, close: float, has_open_profit: bool) -> SmaOffsetSignal:
        """Consume a bar and return entry and exit-arming decisions."""
        if not isfinite(low) or not isfinite(close) or close <= 0.0:
            raise ValueError("low and close must be finite and close must be positive")
        self._closes.append(close)
        fast = self._average(self.fast_period)
        slow = self._average(self.slow_period)
        reference = self._average(self.reference_period)
        if fast is None or slow is None or reference is None:
            return SmaOffsetSignal(False, False)

        distance = (close - slow) / close
        fast_rising = self._previous_fast is not None and fast > self._previous_fast
        slow_falling = self._previous_slow is not None and slow < self._previous_slow
        prior_three = list(self._closes)[-4:-1]
        close_rising_three = len(prior_three) == 3 and all(close > prior for prior in prior_three)
        signal = SmaOffsetSignal(
            enter_long=(
                low < reference
                and distance > self.low_offset
                and fast_rising
                and slow_falling
            ),
            arm_long_exit=(
                close > reference
                and distance > self.high_offset
                and close_rising_three
                and has_open_profit
                and fast > slow
            ),
        )
        self._previous_fast = fast
        self._previous_slow = slow
        return signal

    def reset(self) -> None:
        """Clear all rolling price and SMA state."""
        self._closes.clear()
        self._previous_fast = None
        self._previous_slow = None

    def _average(self, period: int) -> float | None:
        if len(self._closes) < period:
            return None
        values = list(self._closes)[-period:]
        return sum(values) / period


class ConditionalTrailingStop:
    """Track every long close but expose a stop only after an exit signal."""

    def __init__(self, trailing_percent: float) -> None:
        if trailing_percent < 0.0:
            raise ValueError("trailing_percent must be non-negative")
        self.trailing_fraction = trailing_percent * 0.01
        self.candidate: float | None = None
        self.active_stop: float | None = None

    def update_candidate(self, close: float) -> float:
        """Advance the latent stop on every bar while the long is open."""
        candidate = close * (1.0 - self.trailing_fraction)
        self.candidate = candidate if self.candidate is None else max(self.candidate, candidate)
        return self.candidate

    def arm(self) -> float:
        """Create or refresh the persistent source exit order stop price."""
        if self.candidate is None:
            raise ValueError("a trailing candidate is required before arming")
        self.active_stop = self.candidate
        return self.active_stop

    def triggered(self, low: float) -> bool:
        """Return whether a later completed bar crossed the active long stop."""
        return self.active_stop is not None and low <= self.active_stop

    def reset(self) -> None:
        """Clear both the latent and armed stop prices."""
        self.candidate = None
        self.active_stop = None


STRATEGY_SLUG = "sma-offset-fluctuation"


class SmaOffsetFluctuationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ SMA Offset Strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 14
    slow_period: PositiveInt = 100
    reference_period: PositiveInt = 30
    low_offset: float = 0.001
    high_offset: float = 0.0164
    stop_loss_pct: PositiveFloat = 10.0
    trailing_percent: float = 1.35
    warmup_days: PositiveInt = 101
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.96
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SmaOffsetFluctuation(Strategy):
    """Trade the FMZ long-only SMA offset signals and conditional trailing exit.

    V3: managed capital-fraction sizing replaces the balance stake and an always-on
    ``stop_loss_pct`` from the actual average entry is added.
    """

    def __init__(self, config: SmaOffsetFluctuationConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required = config.bar_type.spec.timedelta * (config.slow_period + 1)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signals = SmaOffsetSignalState(
            fast_period=config.fast_period,
            slow_period=config.slow_period,
            reference_period=config.reference_period,
            low_offset=config.low_offset,
            high_offset=config.high_offset,
        )
        self.trailing_stop = ConditionalTrailingStop(config.trailing_percent)
        self._exit_pending = False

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
            self.signals.update(low=data.low.as_double(), close=data.close.as_double(), has_open_profit=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        exit_now = in_position and (
            not is_long
            or self._stop_hit(high, low, is_long=True)
            or self.trailing_stop.triggered(low)
        )

        signal = self.signals.update(
            low=low,
            close=close,
            has_open_profit=is_long and self._has_open_profit(close),
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = False
        if is_long:
            self.trailing_stop.update_candidate(close)
            if signal.arm_long_exit:
                self.trailing_stop.arm()
            return

        self.trailing_stop.reset()
        if signal.enter_long and not self._has_pending():
            self._enter_long(close)

    def _has_open_profit(self, close: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(position.is_long and close > position.avg_px_open for position in positions)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self.trailing_stop.reset()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _qty(self, price: float):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signals.reset()
        self.trailing_stop.reset()

    def on_reset(self) -> None:
        self.signals.reset()
        self.trailing_stop.reset()
        self._exit_pending = False
