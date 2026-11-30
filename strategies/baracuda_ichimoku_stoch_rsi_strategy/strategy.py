"""FMZ Baracuda Ichimoku and StochRSI strategy on completed hourly bars."""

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


def weighted_signal(
    *,
    conversion_line: float,
    base_line: float,
    lead_line_1: float,
    lead_line_2: float,
    stoch_k: float,
    stoch_d: float,
    decision_weight: int,
    ichimoku_strong_weight: int,
    ichimoku_weak_weight: int,
    stoch_rsi_weight: int,
    oversold: int,
    overbought: int,
) -> str | None:
    """Return the FMZ direction when one weighted score exceeds its threshold."""
    strong_long = conversion_line > base_line and lead_line_1 > lead_line_2
    strong_short = conversion_line < base_line and lead_line_1 < lead_line_2
    weak_long = conversion_line > base_line
    weak_short = conversion_line < base_line
    rsi_long = stoch_k > stoch_d and stoch_k < oversold and stoch_d < oversold
    rsi_short = stoch_k < stoch_d and stoch_k > overbought and stoch_d > overbought

    long_score = (
        int(strong_long) * ichimoku_strong_weight
        + int(weak_long) * ichimoku_weak_weight
        + int(rsi_long) * stoch_rsi_weight
    )
    short_score = (
        int(strong_short) * ichimoku_strong_weight
        + int(weak_short) * ichimoku_weak_weight
        + int(rsi_short) * stoch_rsi_weight
    )
    if long_score > decision_weight:
        return "LONG"
    if short_score > decision_weight:
        return "SHORT"
    return None


class _DonchianMidpoint:
    """Maintain a high-low window and return its midpoint when fully warm."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        """Add one completed bar and return the current Donchian midpoint."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class _WilderRsi:
    """Calculate Pine-compatible RSI using Wilder's moving averages."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous_close: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Add a close and return RSI after the required price changes exist."""
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self._period:
                return None
            self._average_gain = sum(self._gains) / self._period
            self._average_loss = sum(self._losses) / self._period
        else:
            self._average_gain = (
                self._average_gain * (self._period - 1) + gain
            ) / self._period
            self._average_loss = (
                self._average_loss * (self._period - 1) + loss
            ) / self._period

        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 0.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))


class _RollingSma:
    """Return a simple moving average after a fixed number of values."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            return None
        return sum(self._values) / self._period


class _StochRsi:
    """Calculate the source RSI stochastic oscillator and both smoothings."""

    def __init__(
        self,
        rsi_period: int,
        stoch_period: int,
        smooth_k: int,
        smooth_d: int,
    ) -> None:
        self._rsi = _WilderRsi(rsi_period)
        self._rsi_values: deque[float] = deque(maxlen=stoch_period)
        self._smooth_k = _RollingSma(smooth_k)
        self._smooth_d = _RollingSma(smooth_d)

    def update(self, close: float) -> tuple[float, float] | None:
        """Return the smoothed K and D pair, or None during warm-up."""
        rsi = self._rsi.update(close)
        if rsi is None:
            return None
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self._rsi_values.maxlen:
            return None
        lowest = min(self._rsi_values)
        highest = max(self._rsi_values)
        raw_k = 0.0 if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        smoothed_k = self._smooth_k.update(raw_k)
        if smoothed_k is None:
            return None
        smoothed_d = self._smooth_d.update(smoothed_k)
        if smoothed_d is None:
            return None
        return smoothed_k, smoothed_d


class BaracudaIchimokuStochRsiStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving every representable FMZ numeric input."""

    instrument_id: InstrumentId
    bar_type: BarType
    decision_weight: int = 50
    ichimoku_strong_weight: int = 35
    ichimoku_standard_weight: int = 20
    ichimoku_weak_weight: int = 20
    stoch_rsi_weight: int = 30
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_2_period: PositiveInt = 52
    displacement: PositiveInt = 5
    rsi_length: PositiveInt = 8
    stoch_length: PositiveInt = 5
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold: int = 20
    overbought: int = 80
    warmup_days: PositiveInt = 3


class BaracudaIchimokuStochRsiStrategy(Strategy):
    """Reverse between long and short positions on weighted source signals.

    The source declares the standard Ichimoku weight but never uses it in either
    score. Displacement only changes plotted cloud placement in Pine, so it also
    remains configurable without affecting entries. No stop-loss or take-profit
    behavior exists in the source.
    """

    def __init__(self, config: BaracudaIchimokuStochRsiStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._reset_indicators()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._update_signal(bar)
        if signal is None:
            return
        if self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ) or self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return
        if signal == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal == "SHORT" and not self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Update source indicators and return a direction after all are warm."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        conversion_line = self._conversion.update(high, low)
        base_line = self._base.update(high, low)
        lead_line_2 = self._lead_line_2.update(high, low)
        stoch_rsi = self._stoch_rsi.update(bar.close.as_double())
        if conversion_line is None or base_line is None or lead_line_2 is None:
            return None
        if stoch_rsi is None:
            return None
        stoch_k, stoch_d = stoch_rsi
        lead_line_1 = (conversion_line + base_line) / 2.0
        return weighted_signal(
            conversion_line=conversion_line,
            base_line=base_line,
            lead_line_1=lead_line_1,
            lead_line_2=lead_line_2,
            stoch_k=stoch_k,
            stoch_d=stoch_d,
            decision_weight=self.config.decision_weight,
            ichimoku_strong_weight=self.config.ichimoku_strong_weight,
            ichimoku_weak_weight=self.config.ichimoku_weak_weight,
            stoch_rsi_weight=self.config.stoch_rsi_weight,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit a managed market entry after close-then-open reversal."""
        assert self.instrument is not None
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _entry_quantity(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="baracuda-ichimoku-stoch-rsi-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="baracuda-ichimoku-stoch-rsi-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _reset_indicators(self) -> None:
        """Recreate every rolling calculation from the configured periods."""
        self._conversion = _DonchianMidpoint(self.config.conversion_period)
        self._base = _DonchianMidpoint(self.config.base_period)
        self._lead_line_2 = _DonchianMidpoint(self.config.lagging_span_2_period)
        self._stoch_rsi = _StochRsi(
            self.config.rsi_length,
            self.config.stoch_length,
            self.config.smooth_k,
            self.config.smooth_d,
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._reset_indicators()
