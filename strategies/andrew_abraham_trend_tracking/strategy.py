from __future__ import annotations

from collections import deque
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


def weighted_moving_average(values: tuple[float, ...]) -> float:
    """Return a linearly weighted average with the newest value weighted most."""
    denominator = len(values) * (len(values) + 1) / 2
    return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator


class TrendTracker:
    """Track the recursive PineScript channel reference and position signal."""

    def __init__(self, length: int, multiplier: float, reverse: bool = False) -> None:
        if length < 1:
            raise ValueError("The channel length must be at least one")
        if multiplier < 1.0:
            raise ValueError("The channel multiplier must be at least one")
        self.length = length
        self.multiplier = multiplier
        self.reverse = reverse
        self.highs: deque[float] = deque(maxlen=length)
        self.lows: deque[float] = deque(maxlen=length)
        self.true_ranges: deque[float] = deque(maxlen=length)
        self.previous_close: float | None = None
        self.reference = 0.0
        self.position = 0

    @property
    def initialized(self) -> bool:
        """Return whether the prior-bar channel can be calculated."""
        return len(self.highs) == self.length and len(self.true_ranges) == self.length

    def update(self, high: float, low: float, close: float) -> int:
        """Consume one bar and return -1, 0, or 1 after optional reversal."""
        was_initialized = self.initialized
        if was_initialized:
            average_range = weighted_moving_average(tuple(self.true_ranges))
            high_limit = max(self.highs) - average_range * self.multiplier
            low_limit = min(self.lows) + average_range * self.multiplier
            if close > high_limit and close > low_limit:
                self.reference = high_limit
            elif close < low_limit and close < high_limit:
                self.reference = low_limit

        if close > self.reference:
            self.position = 1
        elif close < self.reference:
            self.position = -1

        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.highs.append(high)
        self.lows.append(low)
        self.true_ranges.append(true_range)
        self.previous_close = close

        if self.reverse:
            return -self.position
        return self.position

    def reset(self) -> None:
        """Clear all rolling and recursive state."""
        self.highs.clear()
        self.lows.clear()
        self.true_ranges.clear()
        self.previous_close = None
        self.reference = 0.0
        self.position = 0


class AndrewAbrahamTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the Andrew Abraham trend tracking strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 21
    multiplier: PositiveFloat = 3.0
    reverse: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 22


class AndrewAbrahamTrendTracking(Strategy):
    """Faithful bar-based migration of FMZ strategy 438053."""

    def __init__(self, config: AndrewAbrahamTrendTrackingConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.tracker = TrendTracker(config.length, config.multiplier, config.reverse)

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
            self._update_tracker(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        desired_position = self._update_tracker(bar)
        if not self.tracker.initialized or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if desired_position == 1:
            if is_long:
                return
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif desired_position == -1:
            if is_short:
                return
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_tracker(self, bar: Bar) -> int:
        """Update the recursive state and return the desired signed position."""
        return self.tracker.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage))
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="andrew_abraham_trend_tracking", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="andrew_abraham_trend_tracking", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.tracker.reset()
