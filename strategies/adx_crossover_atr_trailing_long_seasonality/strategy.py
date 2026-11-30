from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import PositiveFloat, PositiveInt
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


class PineRma:
    """Calculate Pine Script's RMA using an SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed_values: list[float] = []
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Consume one value and return the current RMA, ignoring unavailable inputs."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed_values.append(value)
            if len(self.seed_values) < self.period:
                return None
            self.value = sum(self.seed_values) / self.period
            self.seed_values.clear()
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


@dataclass(frozen=True)
class IndicatorValues:
    """Return the initialized ``(plus_di, minus_di, adx, atr)`` values for one bar."""

    plus_di: float
    minus_di: float
    adx: float
    atr: float


class DmiAtrEngine:
    """Reproduce the source DMI, ADX, and ATR calculations on completed bars."""

    def __init__(self, di_length: int, adx_smoothing: int, atr_length: int) -> None:
        self.true_range_rma = PineRma(di_length)
        self.plus_dm_rma = PineRma(di_length)
        self.minus_dm_rma = PineRma(di_length)
        self.adx_rma = PineRma(adx_smoothing)
        self.atr_rma = PineRma(atr_length)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.previous_plus_di: float | None = None
        self.previous_minus_di: float | None = None

    def update(self, high: float, low: float, close: float) -> IndicatorValues | None:
        """Consume one OHLC bar and return values after every source indicator initializes."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            upward = high - self.previous_high  # type: ignore[operator]
            downward = self.previous_low - low  # type: ignore[operator]
            plus_dm = upward if upward > downward and upward > 0.0 else 0.0
            minus_dm = downward if downward > upward and downward > 0.0 else 0.0

        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        smoothed_range = self.true_range_rma.update(true_range)
        smoothed_plus = self.plus_dm_rma.update(plus_dm)
        smoothed_minus = self.minus_dm_rma.update(minus_dm)
        atr = self.atr_rma.update(true_range)
        if smoothed_range not in {None, 0.0} and smoothed_plus is not None and smoothed_minus is not None:
            self.previous_plus_di = 100.0 * smoothed_plus / smoothed_range
            self.previous_minus_di = 100.0 * smoothed_minus / smoothed_range
        if self.previous_plus_di is None or self.previous_minus_di is None:
            return None

        directional_sum = self.previous_plus_di + self.previous_minus_di
        denominator = directional_sum if directional_sum != 0.0 else 1.0
        dx = 100.0 * abs(self.previous_plus_di - self.previous_minus_di) / denominator
        adx = self.adx_rma.update(dx)
        if adx is None or atr is None:
            return None
        return IndicatorValues(self.previous_plus_di, self.previous_minus_di, adx, atr)


def is_source_season(occurred_at: datetime) -> bool:
    """Return whether a UTC date belongs to the source's literal seasonal ranges."""
    month = occurred_at.month
    day = occurred_at.day
    return (
        month == 1
        or (month == 2 and day <= 15)
        or (month == 3 and day >= 23)
        or (month == 4 and day <= 17)
        or (month == 5 and day >= 12)
        or (month == 7 and day <= 29)
        or (month == 10 and day >= 15)
        or month == 11
        or (month == 12 and (day <= 2 or 20 <= day <= 27))
    )


@dataclass(frozen=True)
class SignalDecision:
    """Describe the entry condition and initialized ATR for one completed bar."""

    enter_long: bool
    atr: float | None


class SignalEngine:
    """Evaluate the source ADX threshold crossover and directional confirmation."""

    def __init__(
        self,
        di_length: int,
        adx_smoothing: int,
        adx_threshold: float,
        atr_length: int,
        enable_seasonality: bool,
    ) -> None:
        self.indicators = DmiAtrEngine(di_length, adx_smoothing, atr_length)
        self.adx_threshold = adx_threshold
        self.enable_seasonality = enable_seasonality
        self.previous_adx: float | None = None

    def update(self, high: float, low: float, close: float, occurred_at: datetime) -> SignalDecision:
        """Consume one completed bar and return the source-compatible entry decision."""
        values = self.indicators.update(high, low, close)
        if values is None:
            return SignalDecision(False, None)
        crossed_above = (
            self.previous_adx is not None
            and self.previous_adx <= self.adx_threshold
            and values.adx > self.adx_threshold
        )
        self.previous_adx = values.adx
        season_allowed = not self.enable_seasonality or is_source_season(occurred_at)
        return SignalDecision(crossed_above and values.plus_di > values.minus_di and season_allowed, values.atr)


@dataclass(frozen=True)
class PositionDecision:
    """Return a position action and the trailing stop carried into the next bar."""

    action: str | None
    trailing_stop: float | None


def decide_position_action(
    signal: SignalDecision,
    position_open: bool,
    low: float,
    close: float,
    trailing_stop: float | None,
    atr_multiplier: float,
) -> PositionDecision:
    """Apply entry and prior-bar trailing-stop semantics without adding exit filters."""
    if not position_open:
        if signal.enter_long and signal.atr is not None:
            return PositionDecision("ENTER", close - signal.atr * atr_multiplier)
        return PositionDecision(None, None)
    if trailing_stop is not None and low <= trailing_stop:
        return PositionDecision("EXIT", trailing_stop)
    if signal.atr is None:
        return PositionDecision(None, trailing_stop)
    candidate = close - signal.atr * atr_multiplier
    return PositionDecision(None, candidate if trailing_stop is None else max(trailing_stop, candidate))


class AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the effective defaults of FMZ strategy 442923."""

    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    adx_threshold: PositiveFloat = 27.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 5.5
    enable_seasonality: bool = False
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 3


class AdxCrossoverAtrTrailingLongSeasonalityStrategy(Strategy):
    """Long-only hourly migration with literal seasonality and an ATR trailing stop."""

    def __init__(self, config: AdxCrossoverAtrTrailingLongSeasonalityStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source hourly timeframe")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self.trailing_stop: float | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh indicator and signal state machine from the strategy config."""
        return SignalEngine(
            di_length=self.config.di_length,
            adx_smoothing=self.config.adx_smoothing,
            adx_threshold=self.config.adx_threshold,
            atr_length=self.config.atr_length,
            enable_seasonality=self.config.enable_seasonality,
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
        signal = self._update_signal(bar)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        position_open = bool(positions)
        decision = decide_position_action(
            signal=signal,
            position_open=position_open,
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            trailing_stop=self.trailing_stop,
            atr_multiplier=self.config.atr_multiplier,
        )
        self.trailing_stop = decision.trailing_stop
        if self._has_pending_orders():
            return
        if decision.action == "EXIT":
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif decision.action == "ENTER":
            self._submit_entry(bar.close.as_double())

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update source indicators using the completed bar's UTC event date."""
        occurred_at = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            occurred_at=occurred_at,
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, price: float) -> None:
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
            emit_order_sizing_rejection(strategy_slug="adx_crossover_atr_trailing_long_seasonality", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_crossover_atr_trailing_long_seasonality", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity, reduce_only=False))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self.trailing_stop = None
