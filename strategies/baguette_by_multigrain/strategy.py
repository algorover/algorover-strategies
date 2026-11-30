from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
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


@dataclass(frozen=True)
class EnvelopeSignal:
    """Return the completed-bar envelope and its entry direction."""

    jma: float
    upper: float | None
    lower: float | None
    enter_long: bool
    enter_short: bool


class BaguetteSignalCalculator:
    """Reproduce the source JMA, Wilder ATR envelope, and crossover signals."""

    def __init__(
        self,
        jma_length: int,
        jma_phase: int,
        atr_length: int,
        atr_multiplier: float,
    ) -> None:
        if jma_length < 2:
            raise ValueError("JMA length must be at least two")
        if not -100 <= jma_phase <= 100:
            raise ValueError("JMA phase must be between negative 100 and 100")
        if atr_length < 1:
            raise ValueError("ATR length must be positive")
        if atr_multiplier < 0:
            raise ValueError("ATR multiplier cannot be negative")

        self.jma_length = jma_length
        self.jma_phase = jma_phase
        self.atr_length = atr_length
        self.atr_multiplier = atr_multiplier
        self.reset()

    def update(self, high: float, low: float, close: float) -> EnvelopeSignal:
        """Update one completed bar and return the calculated signal structure."""
        source = (high + low + close) / 3.0
        self.bar_count += 1

        previous_lower_band = self.lower_band
        previous_upper_band = self.upper_band
        if previous_lower_band is None or previous_upper_band is None:
            volatility = None
        else:
            delta_lower = abs(source - previous_lower_band)
            delta_upper = abs(source - previous_upper_band)
            volatility = 0.0 if delta_upper == delta_lower else max(delta_upper, delta_lower)

        lagged_volatility = self.volatilities[0] if len(self.volatilities) == 10 else None
        if volatility is None or lagged_volatility is None:
            volatility_sum = None
        else:
            volatility_sum = (self.volatility_sum or 0.0) + 0.1 * (
                volatility - lagged_volatility
            )
        self.volatilities.append(volatility)
        self.volatility_sum = volatility_sum

        if self.bar_count <= 66:
            if volatility_sum is None:
                average_volatility = None
            else:
                average_volatility = (self.average_volatility or 0.0) + 2.0 * (
                    volatility_sum - (self.average_volatility or 0.0)
                ) / 66.0
        else:
            self.volatility_sums.append(volatility_sum)
            values = [value for value in self.volatility_sums if value is not None]
            average_volatility = sum(values) / 65.0 if len(values) == 65 else None
        if self.bar_count <= 66:
            self.volatility_sums.append(volatility_sum)
        self.average_volatility = average_volatility

        half_length = 0.5 * (self.jma_length - 1)
        length_power = max(math.log(math.sqrt(half_length), 2) + 2.0, 0.0)
        volatility_power = max(length_power - 2.0, 0.5)
        if average_volatility is not None and average_volatility > 0 and volatility is not None:
            relative_volatility = volatility / average_volatility
        else:
            relative_volatility = 0.0
        relative_limit = length_power ** (1.0 / volatility_power)
        relative_volatility = min(max(relative_volatility, 1.0), relative_limit)
        adaptive_power = relative_volatility**volatility_power
        length_scale = math.sqrt(half_length) * length_power
        band_beta = length_scale / (length_scale + 1.0)
        band_factor = band_beta ** math.sqrt(adaptive_power)

        if self.bar_count == 1:
            self.lower_band = source
            self.upper_band = source
        else:
            assert previous_lower_band is not None
            assert previous_upper_band is not None
            self.lower_band = source - band_factor * abs(source - previous_lower_band)
            self.upper_band = source + band_factor * abs(source - previous_upper_band)

        beta = 0.45 * (half_length - 1.0) / (0.45 * (half_length - 1.0) + 2.0)
        phase_ratio = self.jma_phase / 100.0 + 1.5
        alpha = beta**adaptive_power
        self.ma1 = (1.0 - alpha) * source + alpha * self.ma1
        self.det0 = (source - self.ma1) * (1.0 - beta) + beta * self.det0
        ma2 = self.ma1 + phase_ratio * self.det0
        self.det1 = (
            (ma2 - self.jma) * (1.0 - alpha) ** 2 + alpha**2 * self.det1
        )
        self.jma += self.det1

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.true_ranges.append(true_range)
        if self.atr is None and len(self.true_ranges) == self.atr_length:
            self.atr = sum(self.true_ranges) / self.atr_length
        elif self.atr is not None:
            self.atr = (
                self.atr * (self.atr_length - 1) + true_range
            ) / self.atr_length

        jma_changed = self.previous_jma is None or self.jma != self.previous_jma
        if jma_changed and self.atr is not None:
            self.envelope_atr = self.atr
        upper = (
            self.jma + self.envelope_atr * self.atr_multiplier
            if self.envelope_atr is not None
            else None
        )
        lower = (
            self.jma - self.envelope_atr * self.atr_multiplier
            if self.envelope_atr is not None
            else None
        )
        enter_long = (
            lower is not None
            and self.previous_source is not None
            and self.previous_lower is not None
            and source > lower
            and self.previous_source <= self.previous_lower
        )
        enter_short = (
            upper is not None
            and self.previous_source is not None
            and self.previous_upper is not None
            and source < upper
            and self.previous_source >= self.previous_upper
        )

        self.previous_close = close
        self.previous_source = source
        self.previous_jma = self.jma
        self.previous_upper = upper
        self.previous_lower = lower
        return EnvelopeSignal(self.jma, upper, lower, enter_long, enter_short)

    def reset(self) -> None:
        """Clear all completed-bar and recursive indicator state."""
        self.bar_count = 0
        self.lower_band: float | None = None
        self.upper_band: float | None = None
        self.volatilities: deque[float | None] = deque(maxlen=10)
        self.volatility_sum: float | None = None
        self.volatility_sums: deque[float | None] = deque(maxlen=65)
        self.average_volatility: float | None = None
        self.ma1 = 0.0
        self.det0 = 0.0
        self.jma = 0.0
        self.det1 = 0.0
        self.true_ranges: deque[float] = deque(maxlen=self.atr_length)
        self.atr: float | None = None
        self.envelope_atr: float | None = None
        self.previous_close: float | None = None
        self.previous_source: float | None = None
        self.previous_jma: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None


class BaguetteByMultigrainStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable inputs of FMZ strategy 361794."""

    instrument_id: InstrumentId
    bar_type: BarType
    jma_length: PositiveInt = 144
    jma_phase: int = 34
    atr_length: PositiveInt = 34
    atr_multiplier: float = 3.0
    trade_size: PositiveFloat = 0.01
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 8


class BaguetteByMultigrainStrategy(Strategy):
    """Reverse a configured position when HLC3 crosses the opposite JMA ATR envelope."""

    def __init__(self, config: BaguetteByMultigrainStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.calculator = BaguetteSignalCalculator(
            config.jma_length,
            config.jma_phase,
            config.atr_length,
            config.atr_multiplier,
        )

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
            self._update_calculator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_calculator(bar)
        if self._has_pending_orders():
            return
        if signal.enter_long and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_entry(OrderSide.BUY, bar.close.as_double())
        elif signal.enter_short and not self.portfolio.is_net_short(self.config.instrument_id):
            self._submit_entry(OrderSide.SELL, bar.close.as_double())

    def _update_calculator(self, bar: Bar) -> EnvelopeSignal:
        return self.calculator.update(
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

    def _submit_entry(self, order_side: OrderSide, price: float) -> None:
        """Submit one configured unit, doubled when reversing an opposite position."""
        assert self.instrument is not None
        reversing = (
            order_side == OrderSide.BUY
            and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            order_side == OrderSide.SELL
            and self.portfolio.is_net_long(self.config.instrument_id)
        )
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), strategy_size_multiplier=2.0 if reversing else 1.0, current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="baguette-by-multigrain", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="baguette-by-multigrain", instrument_id=str(self.config.instrument_id), context={"initial_capital": decision.initial_capital, "leverage": decision.leverage, "order_fraction": decision.order_fraction, "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "reversing": reversing})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.calculator.reset()
