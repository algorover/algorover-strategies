from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


class PineEma:
    """Calculate Pine's recursive EMA with its first-value seed."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Add one close and return the current EMA."""
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class PineAdx:
    """Reproduce the source's explicit directional-movement smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.smoothed_range = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0
        self.dx_values: deque[float] = deque(maxlen=period)
        self.previous_high = 0.0
        self.previous_low = 0.0
        self.previous_close = 0.0

    def update(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        """Return ``(plus_di, adx)`` after the source SMA window initializes."""
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        upward = high - self.previous_high
        downward = self.previous_low - low
        plus_movement = max(upward, 0.0) if upward > downward else 0.0
        minus_movement = max(downward, 0.0) if downward > upward else 0.0

        self.smoothed_range += true_range - self.smoothed_range / self.period
        self.smoothed_plus += plus_movement - self.smoothed_plus / self.period
        self.smoothed_minus += minus_movement - self.smoothed_minus / self.period
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if self.smoothed_range == 0.0:
            return None

        plus_di = 100.0 * self.smoothed_plus / self.smoothed_range
        minus_di = 100.0 * self.smoothed_minus / self.smoothed_range
        directional_sum = plus_di + minus_di
        if directional_sum == 0.0:
            return None
        self.dx_values.append(100.0 * abs(plus_di - minus_di) / directional_sum)
        if len(self.dx_values) < self.period:
            return None
        return plus_di, sum(self.dx_values) / self.period


@dataclass(frozen=True)
class SignalDecision:
    """Describe source entry, add, and indicator-exit conditions for one bar."""

    enter_long: bool
    bullish_cross: bool
    exit_cross: bool


class SignalEngine:
    """Evaluate the FMZ ADX crossover conditions on completed daily bars."""

    def __init__(self, adx_length: int, threshold: float, fast_ema_period: int, slow_ema_period: int) -> None:
        self.adx = PineAdx(adx_length)
        self.threshold = threshold
        self.fast_ema = PineEma(fast_ema_period)
        self.slow_ema = PineEma(slow_ema_period)
        self.previous_plus_di: float | None = None
        self.previous_adx: float | None = None

    def update(self, high: float, low: float, close: float) -> SignalDecision:
        """Return all source conditions after consuming one completed bar."""
        fast_ema = self.fast_ema.update(close)
        slow_ema = self.slow_ema.update(close)
        values = self.adx.update(high, low, close)
        if values is None:
            return SignalDecision(False, False, False)

        plus_di, adx = values
        bullish_cross = (
            self.previous_plus_di is not None
            and self.previous_adx is not None
            and plus_di > adx
            and self.previous_plus_di <= self.previous_adx
        )
        bearish_cross = (
            self.previous_plus_di is not None
            and self.previous_adx is not None
            and plus_di < adx
            and self.previous_plus_di >= self.previous_adx
        )
        self.previous_plus_di = plus_di
        self.previous_adx = adx
        return SignalDecision(
            enter_long=adx < self.threshold and bullish_cross and fast_ema > slow_ema,
            bullish_cross=bullish_cross,
            exit_cross=adx > self.threshold and bearish_cross,
        )


def decide_position_action(
    decision: SignalDecision,
    close: float,
    average_price: float | None,
    entry_count: float,
    stop_loss_pct: float,
    max_entries: int,
) -> str | None:
    """Return ``ENTER``, ``ADD``, ``EXIT``, or no position action for one bar."""
    if average_price is None:
        return "ENTER" if decision.enter_long else None
    stop_price = average_price * (1.0 - stop_loss_pct / 100.0)
    if close < stop_price or decision.exit_cross:
        return "EXIT"
    if entry_count < max_entries and close < average_price and decision.bullish_cross:
        return "ADD"
    return None


class AdxCrossoverTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 434707."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 11
    threshold: PositiveFloat = 30.0
    fast_ema_period: PositiveInt = 13
    slow_ema_period: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 10000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    max_entries: PositiveInt = 3
    warmup_days: PositiveInt = 55


class AdxCrossoverTrendStrategy(Strategy):
    """Long-only bar migration of the FMZ ADX crossover strategy."""

    def __init__(self, config: AdxCrossoverTrendStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source daily timeframe")
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.stop_loss_pct >= 100.0:
            raise ValueError("stop_loss_pct must be less than 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._entry_count = 0

    def _new_signal_engine(self) -> SignalEngine:
        """Build a fresh source-compatible signal engine."""
        return SignalEngine(
            adx_length=self.config.adx_length,
            threshold=self.config.threshold,
            fast_ema_period=self.config.fast_ema_period,
            slow_ema_period=self.config.slow_ema_period,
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
        decision = self._update_signal(bar)
        if self._has_pending_orders():
            return

        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        position = positions[0] if positions else None
        average_price = float(position.avg_px_open) if position is not None else None
        entry_count = float(self._entry_count) if position is not None else 0.0
        action = decide_position_action(
            decision=decision,
            close=bar.close.as_double(),
            average_price=average_price,
            entry_count=entry_count,
            stop_loss_pct=self.config.stop_loss_pct,
            max_entries=self.config.max_entries,
        )
        if action == "EXIT":
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
        elif action in {"ENTER", "ADD"}:
            self._submit_entry(bar.close.as_double())
            self._entry_count += 1

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update indicators and return the source conditions for one bar."""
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
            emit_order_sizing_rejection(strategy_slug="adx_crossover_trend_strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="adx_crossover_trend_strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=OrderSide.BUY, quantity=quantity, reduce_only=False))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
