from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import asin
from math import comb
from math import cos
from math import sqrt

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RecursiveGaussianFilter:
    """Apply the source Gaussian recurrence for one fixed pole count."""

    def __init__(self, alpha: float, poles: int) -> None:
        self.alpha = alpha
        self.poles = poles
        self._history: deque[float] = deque(maxlen=poles)

    def update(self, source: float) -> float:
        """Return the current value, treating unavailable history as zero."""
        complement = 1.0 - self.alpha
        value = self.alpha**self.poles * source
        for offset in range(1, self.poles + 1):
            previous = self._history[offset - 1] if offset <= len(self._history) else 0.0
            sign = 1.0 if offset % 2 == 1 else -1.0
            value += (
                sign
                * comb(self.poles, offset)
                * complement**offset
                * previous
            )
        self._history.appendleft(value)
        return value

    def reset(self) -> None:
        self._history.clear()


@dataclass(frozen=True)
class ChannelValue:
    """Represent the current Gaussian center line and channel boundaries."""

    center: float
    upper: float
    lower: float


@dataclass(frozen=True)
class CrossSignal:
    """Represent source-faithful crossings of close and the upper band."""

    enter_long: bool
    exit_long: bool


def evaluate_crossing(
    *,
    previous_close: float | None,
    previous_upper: float | None,
    close: float,
    upper: float,
) -> CrossSignal:
    """Return Pine crossover and crossunder results for completed bars."""
    if previous_close is None or previous_upper is None:
        return CrossSignal(enter_long=False, exit_long=False)
    return CrossSignal(
        enter_long=previous_close <= previous_upper and close > upper,
        exit_long=previous_close >= previous_upper and close < upper,
    )


class GaussianChannelState:
    """Track price and true-range Gaussian filters from the FMZ source."""

    def __init__(
        self,
        *,
        poles: int,
        sampling_period: int,
        filtered_true_range_multiplier: float,
        reduced_lag_mode: bool,
        fast_response_mode: bool,
    ) -> None:
        if not 1 <= poles <= 9:
            raise ValueError("poles must be between 1 and 9")
        if sampling_period < 2:
            raise ValueError("sampling_period must be at least 2")
        if filtered_true_range_multiplier < 0.0:
            raise ValueError("filtered_true_range_multiplier must not be negative")

        beta = (1.0 - cos(4.0 * asin(1.0) / sampling_period)) / (
            1.414 ** (2.0 / poles) - 1.0
        )
        alpha = -beta + sqrt(beta**2 + 2.0 * beta)
        self.multiplier = filtered_true_range_multiplier
        self.reduced_lag_mode = reduced_lag_mode
        self.fast_response_mode = fast_response_mode
        self.lag = int((sampling_period - 1) / (2 * poles))
        self._source_filter = RecursiveGaussianFilter(alpha, poles)
        self._source_one_pole = (
            self._source_filter if poles == 1 else RecursiveGaussianFilter(alpha, 1)
        )
        self._range_filter = RecursiveGaussianFilter(alpha, poles)
        self._range_one_pole = (
            self._range_filter if poles == 1 else RecursiveGaussianFilter(alpha, 1)
        )
        history_size = max(self.lag + 1, 1)
        self._source_history: deque[float] = deque(maxlen=history_size)
        self._range_history: deque[float] = deque(maxlen=history_size)
        self._previous_close: float | None = None

    def update(self, *, high: float, low: float, close: float) -> ChannelValue:
        """Return the channel after consuming one completed HLC3 bar."""
        source = (high + low + close) / 3.0
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        source_input = self._lag_adjusted(source, self._source_history)
        range_input = self._lag_adjusted(true_range, self._range_history)
        filtered_source = self._source_filter.update(source_input)
        filtered_range = self._range_filter.update(range_input)
        one_pole_source = self._source_one_pole.update(source_input)
        one_pole_range = self._range_one_pole.update(range_input)
        if self.fast_response_mode:
            filtered_source = (filtered_source + one_pole_source) / 2.0
            filtered_range = (filtered_range + one_pole_range) / 2.0

        width = filtered_range * self.multiplier
        return ChannelValue(
            center=filtered_source,
            upper=filtered_source + width,
            lower=filtered_source - width,
        )

    def _lag_adjusted(self, value: float, history: deque[float]) -> float:
        """Store the raw series value and apply the optional source lag reduction."""
        lagged = history[self.lag - 1] if self.lag > 0 and len(history) >= self.lag else None
        history.appendleft(value)
        if self.reduced_lag_mode and lagged is not None:
            return value + (value - lagged)
        return value

    def reset(self) -> None:
        self._source_filter.reset()
        if self._source_one_pole is not self._source_filter:
            self._source_one_pole.reset()
        self._range_filter.reset()
        if self._range_one_pole is not self._range_filter:
            self._range_one_pole.reset()
        self._source_history.clear()
        self._range_history.clear()
        self._previous_close = None


STRATEGY_SLUG = "gaussian-channel-trend-following"


class GaussianChannelTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Gaussian Channel trend-following strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    poles: PositiveInt = 4
    sampling_period: PositiveInt = 144
    filtered_true_range_multiplier: float = 1.414
    reduced_lag_mode: bool = False
    fast_response_mode: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 192
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.011


class GaussianChannelTrendFollowing(Strategy):
    """Enter long above the Gaussian upper band and exit below that band.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` of ``initial_capital`` x ``leverage``,
    replacing the legacy fixed 1-unit ``trade_size``). The source band-cross exit is kept.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage below the actual average entry price. Every
    exit latches (cancel open orders, keep closing reduce-only) until flat with nothing
    pending. A net position without a strategy position record (e.g. after a restart) is
    closed through the latch. Entries fire only on an upper-band crossover, so a stopped
    position is re-entered only at the next crossover.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: GaussianChannelTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.channel = GaussianChannelState(
            poles=config.poles,
            sampling_period=config.sampling_period,
            filtered_true_range_multiplier=float(
                config.filtered_true_range_multiplier,
            ),
            reduced_lag_mode=config.reduced_lag_mode,
            fast_response_mode=config.fast_response_mode,
        )
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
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
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            return

        if is_long and signal.exit_long:
            self._latch_exit(True)
        elif signal.enter_long and not in_position:
            self._enter_long(bar.close.as_double())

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

    def _update(self, bar: Bar) -> CrossSignal:
        """Update the channel and return crossings for one completed bar."""
        close = bar.close.as_double()
        channel = self.channel.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        signal = evaluate_crossing(
            previous_close=self._previous_close,
            previous_upper=self._previous_upper,
            close=close,
            upper=channel.upper,
        )
        self._previous_close = close
        self._previous_upper = channel.upper
        return signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.channel.reset()
        self._previous_close = None
        self._previous_upper = None
        self._exit_pending = False
