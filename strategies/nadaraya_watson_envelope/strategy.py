from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nadaraya-watson-envelope"


class RationalQuadraticKernel:
    """Calculate the Pine rational-quadratic regression over h + 1 values."""

    def __init__(self, lookback_window: int, relative_weighting: float, start_bar: int) -> None:
        self.lookback_window = lookback_window
        self._values: deque[float] = deque(maxlen=lookback_window + 1)
        denominator = 2.0 * relative_weighting * lookback_window * lookback_window
        self._weights = [
            (1.0 + ((start_bar - lag) ** 2) / denominator) ** (-relative_weighting)
            for lag in range(lookback_window + 1)
        ]
        self._weight_sum = sum(self._weights)

    def update(self, value: float) -> float | None:
        """Return the current estimate, or None until every Pine lag exists."""
        if value <= 0.0:
            raise ValueError("Kernel inputs must be positive")
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        newest_first = reversed(self._values)
        weighted_log = sum(
            weight * math.log(sample)
            for weight, sample in zip(self._weights, newest_first, strict=True)
        )
        return math.exp(weighted_log / self._weight_sum)

    def reset(self) -> None:
        self._values.clear()


class LogWilderAtr:
    """Track Pine RMA true range for log-scaled envelope estimates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return log ATR after the initial simple-average seed is complete."""
        log_high = math.log(high)
        log_low = math.log(low)
        log_close = math.log(close)
        true_range = log_high - log_low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(log_high - self._previous_close),
                abs(log_low - self._previous_close),
            )
        self._previous_close = log_close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
            return self.value
        self.value = ((self.period - 1.0) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._seed.clear()


@dataclass(frozen=True)
class EnvelopeSnapshot:
    """Contain regression estimates and optional plotted envelope boundaries."""

    close: float
    high: float
    low: float
    upper_near: float | None
    upper_far: float | None
    lower_near: float | None
    lower_far: float | None


class EnvelopeState:
    """Track the three regressions and the log ATR used by the FMZ source."""

    def __init__(
        self,
        *,
        lookback_window: int,
        relative_weighting: float,
        start_regression_bar: int,
        atr_length: int,
        near_atr_factor: float,
        far_atr_factor: float,
    ) -> None:
        kernel_args = (lookback_window, relative_weighting, start_regression_bar)
        self._close_kernel = RationalQuadraticKernel(*kernel_args)
        self._high_kernel = RationalQuadraticKernel(*kernel_args)
        self._low_kernel = RationalQuadraticKernel(*kernel_args)
        self._atr = LogWilderAtr(atr_length)
        self._near_atr_factor = near_atr_factor
        self._far_atr_factor = far_atr_factor

    def update(self, high: float, low: float, close: float) -> EnvelopeSnapshot | None:
        """Return one source-equivalent snapshot when all regressions are ready."""
        envelope_close = self._close_kernel.update(close)
        envelope_high = self._high_kernel.update(high)
        envelope_low = self._low_kernel.update(low)
        if envelope_close is None or envelope_high is None or envelope_low is None:
            return None
        atr = self._atr.update(envelope_high, envelope_low, envelope_close)
        if atr is None:
            return EnvelopeSnapshot(
                envelope_close,
                envelope_high,
                envelope_low,
                None,
                None,
                None,
                None,
            )
        log_envelope = math.log(envelope_close)
        return EnvelopeSnapshot(
            envelope_close,
            envelope_high,
            envelope_low,
            math.exp(log_envelope + self._near_atr_factor * atr),
            math.exp(log_envelope + self._far_atr_factor * atr),
            math.exp(log_envelope - self._near_atr_factor * atr),
            math.exp(log_envelope - self._far_atr_factor * atr),
        )

    def reset(self) -> None:
        self._close_kernel.reset()
        self._high_kernel.reset()
        self._low_kernel.reset()
        self._atr.reset()


@dataclass(frozen=True)
class SignalState:
    """Represent the source long-entry and long-exit crossovers for one bar."""

    long_entry: bool
    long_exit: bool


def evaluate_signals(
    *,
    previous_close: float,
    close: float,
    previous_envelope_low: float,
    envelope_low: float,
    previous_envelope_high: float,
    envelope_high: float,
) -> SignalState:
    """Return Pine-compatible crossover signals without changing direction."""
    return SignalState(
        long_entry=close > envelope_low and previous_close <= previous_envelope_low,
        long_exit=envelope_high > close and previous_envelope_high <= previous_close,
    )


class NadarayaWatsonEnvelopeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Nadaraya-Watson envelope strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_window: PositiveInt = 8
    relative_weighting: PositiveFloat = 8.0
    start_regression_bar: PositiveInt = 25
    atr_length: PositiveInt = 60
    near_atr_factor: PositiveFloat = 1.5
    far_atr_factor: PositiveFloat = 2.0
    warmup_days: PositiveInt = 68
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.25


class NadarayaWatsonEnvelopeStrategy(Strategy):
    """Enter and close long positions on regression-envelope crossovers.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``allocation_percent``). The source exits only on the upper-envelope cross, so
    ``stop_loss_pct`` closes the long when a completed bar low breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NadarayaWatsonEnvelopeConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.envelope = EnvelopeState(
            lookback_window=config.lookback_window,
            relative_weighting=float(config.relative_weighting),
            start_regression_bar=config.start_regression_bar,
            atr_length=config.atr_length,
            near_atr_factor=float(config.near_atr_factor),
            far_atr_factor=float(config.far_atr_factor),
        )
        self._previous_close: float | None = None
        self._previous_snapshot: EnvelopeSnapshot | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signal is None or self._has_pending():
            return
        if is_long and signal.long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and signal.long_entry:
            self._enter(bar.close.as_double())

    def _update(self, bar: Bar) -> SignalState | None:
        """Advance state and return signals once current and prior estimates exist."""
        close = bar.close.as_double()
        snapshot = self.envelope.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        signal: SignalState | None = None
        if (
            snapshot is not None
            and self._previous_snapshot is not None
            and self._previous_close is not None
        ):
            signal = evaluate_signals(
                previous_close=self._previous_close,
                close=close,
                previous_envelope_low=self._previous_snapshot.low,
                envelope_low=snapshot.low,
                previous_envelope_high=self._previous_snapshot.high,
                envelope_high=snapshot.high,
            )
        self._previous_close = close
        if snapshot is not None:
            self._previous_snapshot = snapshot
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, close: float) -> None:
        """Submit a market buy sized by the shared managed capital-fraction decision."""
        quantity = self._quantity(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
