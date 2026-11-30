from __future__ import annotations

from datetime import timedelta
from enum import Enum

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-crossover-strategy"


class SignalDirection(Enum):
    """Represent the direction emitted by a completed source bar."""

    LONG = "long"
    SHORT = "short"


def crossover_direction(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    medium: float,
    slow: float,
) -> SignalDirection | None:
    """Return the Pine crossover direction after the medium-EMA confirmation."""
    if previous_fast <= previous_slow and fast > slow and medium > slow:
        return SignalDirection.LONG
    if previous_fast >= previous_slow and fast < slow and medium < slow:
        return SignalDirection.SHORT
    return None


def protective_prices(
    direction: SignalDirection,
    close: float,
    atr: float,
    risk_multiplier: float,
) -> tuple[float, float]:
    """Return the source stop-loss and take-profit prices."""
    distance = atr * risk_multiplier
    if close <= 0.0 or distance <= 0.0:
        raise ValueError("Close, ATR, and risk multiplier must produce positive prices")
    if direction is SignalDirection.LONG:
        return close - distance, close + distance * 2.0
    return close + distance, close - distance * 2.0


def allocation_quantity(equity: float, close: float, allocation_pct: float) -> float:
    """Return base quantity for Pine's percent-of-equity position sizing."""
    if equity <= 0.0 or close <= 0.0 or allocation_pct <= 0.0:
        raise ValueError("Equity, close, and allocation percentage must be positive")
    return equity * allocation_pct / 100.0 / close


class WilderAverageTrueRange:
    """Calculate Pine-compatible ATR using Wilder's recursive moving average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.reset()

    def update(self, high: float, low: float, close: float) -> None:
        """Consume one completed bar and update the current ATR value."""
        if high < low:
            raise ValueError("Bar high must not be below bar low")
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if not self.initialized:
            self._seed_sum += true_range
            self._count += 1
            if self._count == self.period:
                self.value = self._seed_sum / self.period
                self.initialized = True
            return
        self.value = ((self.value * (self.period - 1)) + true_range) / self.period

    def reset(self) -> None:
        """Restore the indicator to its empty state."""
        self.value = 0.0
        self.initialized = False
        self._count = 0
        self._seed_sum = 0.0
        self._previous_close: float | None = None


class TripleEmaCrossoverStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the triple-EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 10
    medium_ema_period: PositiveInt = 25
    slow_ema_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    risk_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class TripleEmaCrossoverStrategy(Strategy):
    """Migrate the completed-bar behavior of FMZ strategy 449956.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source 10%
    percent-of-equity allocation maps to ``leverage x order_fraction`` = 0.1 of initial
    capital). The source bracket (reduce-only signal-bar ATR stop-market and take-
    profit) remains the loss exit. A position found without working exits (e.g. after a
    restart) is closed through a reduce-only latch because the ATR distance is not a
    fixed preset. A reversal cancels the exits, closes reduce-only first and opens the
    new side only after ``on_position_closed`` proves the account flat with nothing
    pending (the source closed and re-entered on the same bar).
    """

    def __init__(self, config: TripleEmaCrossoverStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not config.fast_ema_period < config.medium_ema_period < config.slow_ema_period:
            raise ValueError("EMA periods must satisfy fast < medium < slow")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[SignalDirection, float] | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.medium_ema = ExponentialMovingAverage(config.medium_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.atr = WilderAverageTrueRange(config.atr_period)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        direction = self._update_indicators(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._has_pending_orders()
        if self._exit_pending or unprotected:
            # Position without working bracket exits: close rather than hold unprotected.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None:
            return

        if (direction is SignalDirection.LONG and is_long) or (
            direction is SignalDirection.SHORT and is_short
        ):
            return
        close = bar.close.as_double()
        if is_long or is_short:
            self._deferred_entry = (direction, close)
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._submit_bracket(direction, close)

    def _update_indicators(self, bar: Bar) -> SignalDirection | None:
        """Update all indicators and return the completed-bar crossover, if any."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.medium_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.atr.update(high, low, close)

        if not (
            self.fast_ema.initialized
            and self.medium_ema.initialized
            and self.slow_ema.initialized
            and self.atr.initialized
        ):
            return None

        fast = self.fast_ema.value
        slow = self.slow_ema.value
        direction = None
        if self._previous_fast is not None and self._previous_slow is not None:
            direction = crossover_direction(
                self._previous_fast,
                self._previous_slow,
                fast,
                self.medium_ema.value,
                slow,
            )
        self._previous_fast = fast
        self._previous_slow = slow
        return direction

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, direction: SignalDirection, close: float) -> bool:
        """Submit the sized market entry with fixed signal-bar ATR reduce-only exits."""
        assert self.instrument is not None
        try:
            stop_loss, take_profit = protective_prices(
                direction,
                close,
                self.atr.value,
                self.config.risk_multiplier,
            )
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Unable to create the bracket: {exc}")
            return False
        quantity = self._qty(close)
        if quantity is None:
            return False

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=(
                OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL
            ),
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_price=target_price,
            sl_trigger_price=stop_price,
        )
        return True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_bracket(direction, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self.atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
