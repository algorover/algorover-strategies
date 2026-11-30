from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt

from nautilus_trader.indicators import SimpleMovingAverage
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


def pearson_correlation(left: tuple[float, ...], right: tuple[float, ...]) -> float | None:
    """Return the Pearson correlation, or ``None`` for an undefined result."""
    if len(left) != len(right) or not left:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    covariance = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = sqrt(left_variance * right_variance)
    if denominator == 0.0:
        return None
    return covariance / denominator


def crossover_signals(
    *,
    previous_close: float | None,
    previous_sma: float | None,
    close: float,
    sma: float,
    probability_average: float,
) -> tuple[bool, bool]:
    """Return ``(long, short)`` from the probability gate and SMA crossing."""
    if previous_close is None or previous_sma is None:
        return False, False
    return (
        probability_average > 0.51 and previous_close <= previous_sma and close > sma,
        probability_average < 0.51 and previous_close >= previous_sma and close < sma,
    )


class AITrendPredictorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ AI Trend Predictor strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length_a: PositiveInt = 24
    length_b: PositiveInt = 192
    length_c: PositiveInt = 10
    future_length: PositiveInt = 5
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 192


class AITrendPredictor(Strategy):
    """Trade SMA crosses gated by range autocorrelation probability.

    The FMZ source enters long above the 192-bar SMA when the ten-bar average
    of positive range-autocorrelation observations is above 0.51. It enters
    short on the opposite cross when that average is below 0.51. Opposite
    entries reverse the current position, and the source defines no stop-loss
    or take-profit behavior. ``length_a`` and ``future_length`` are retained
    because they are source inputs, although their derived values are plot-only.
    """

    def __init__(self, config: AITrendPredictorConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.slow_sma = SimpleMovingAverage(config.length_b)
        self.probability_sma = SimpleMovingAverage(config.length_c)
        self._ranges: deque[float] = deque(maxlen=config.length_c + 1)
        self._previous_close: float | None = None
        self._previous_sma: float | None = None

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
        long_signal, short_signal = self._update(bar)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update completed-bar state and return the current signal pair."""
        close = bar.close.as_double()
        bar_range = bar.high.as_double() - bar.low.as_double()
        self.slow_sma.update_raw(close)
        self._ranges.append(bar_range)

        correlation = None
        if len(self._ranges) == self.config.length_c + 1:
            values = tuple(self._ranges)
            correlation = pearson_correlation(values[1:], values[:-1])
        self.probability_sma.update_raw(1.0 if correlation is not None and correlation > 0.0 else 0.0)

        signals = (False, False)
        if self.slow_sma.initialized and self.probability_sma.initialized:
            signals = crossover_signals(
                previous_close=self._previous_close,
                previous_sma=self._previous_sma,
                close=close,
                sma=self.slow_sma.value,
                probability_average=self.probability_sma.value,
            )
            self._previous_sma = self.slow_sma.value
        else:
            self._previous_sma = self.slow_sma.value if self.slow_sma.initialized else None
        self._previous_close = close
        return signals

    def _has_pending(self) -> bool:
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
            emit_order_sizing_rejection(strategy_slug="ai_trend_predictor", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="ai_trend_predictor", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.slow_sma.reset()
        self.probability_sma.reset()
        self._ranges.clear()
        self._previous_close = None
        self._previous_sma = None
