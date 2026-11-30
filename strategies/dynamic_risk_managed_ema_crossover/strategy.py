from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-risk-managed-ema-crossover"


class DynamicRiskManagedEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    risk_percent: PositiveFloat = 1.0
    reward_multiplier: PositiveFloat = 2.0
    trail_offset_percent: PositiveFloat = 0.5
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class _CrossSignal:
    """Directional transition emitted for one completed bar."""

    enter_long: bool = False
    exit_long: bool = False


@dataclass
class _LongRiskState:
    """Fixed entry bracket and trailing state expressed in price units."""

    stop_price: float
    take_profit_price: float
    trail_offset: float
    highest_price: float


class DynamicRiskManagedEmaCrossover(Strategy):
    """Trade the FMZ long-only daily EMA crossover with dynamic risk sizing.

    A bullish fast/slow EMA crossover opens a long. The source-sized stop,
    take-profit, and trailing offset are frozen from the signal close. Protective
    exits are evaluated from completed bars, with the existing stop checked before
    the profit target when both prices occur in the same bar.

    The source equity-risk size (equity x risk / (close x risk)) always equals the full
    account balance in notional, so V3 maps it to ``order_fraction`` 1.0 through the shared
    managed capital-fraction decision with the Runtime exposure snapshot; ``risk_percent``
    still sets the stop distance. Protective and crossover exits latch (cancel open orders,
    keep closing reduce-only) until flat with nothing pending, and a long without frozen
    risk levels is closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DynamicRiskManagedEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.risk_percent < 100.0:
            raise ValueError("risk_percent must be at least 0.1 and below 100")
        if config.trail_offset_percent > 100.0:
            raise ValueError("trail_offset_percent must be <= 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._long_risk: _LongRiskState | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        protective_exit = self._advance_risk_state(high=high, low=low)
        signal = self._update_indicators(bar)
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and (protective_exit or self._long_risk is None)):
            # A position without frozen risk levels is closed rather than held unprotected.
            if self._latch_exit(in_position):
                return
            in_position = False
        if signal is None:
            return

        if signal.exit_long:
            self._latch_exit(in_position)
            return

        if (
            signal.enter_long
            and not in_position
            and not self._has_open_long()
            and not self._has_pending()
        ):
            quantity = self._quantity(close)
            if quantity is None:
                return
            self._long_risk = self._new_risk_state(close)
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _update_indicators(self, bar: Bar) -> _CrossSignal | None:
        self._fast_ema.update_raw(bar.close.as_double())
        self._slow_ema.update_raw(bar.close.as_double())
        if not (self._fast_ema.initialized and self._slow_ema.initialized):
            return None
        return self._evaluate_cross(float(self._fast_ema.value), float(self._slow_ema.value))

    def _evaluate_cross(self, fast: float, slow: float) -> _CrossSignal:
        """Return crossover signals and retain the current pair for the next bar."""

        enter_long = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and fast > slow
            and self._previous_fast <= self._previous_slow
        )
        exit_long = (
            self._previous_fast is not None
            and self._previous_slow is not None
            and fast < slow
            and self._previous_fast >= self._previous_slow
        )
        self._previous_fast = fast
        self._previous_slow = slow
        return _CrossSignal(enter_long=enter_long, exit_long=exit_long)

    def _new_risk_state(self, close: float) -> _LongRiskState:
        risk_fraction = float(self.config.risk_percent) / 100.0
        trail_fraction = float(self.config.trail_offset_percent) / 100.0
        return _LongRiskState(
            stop_price=close * (1.0 - risk_fraction),
            take_profit_price=close * (1.0 + float(self.config.reward_multiplier) * risk_fraction),
            trail_offset=close * trail_fraction,
            highest_price=close,
        )

    def _advance_risk_state(self, *, high: float, low: float) -> bool:
        """Evaluate the prior trailing level, then advance it after a surviving bar."""

        state = self._long_risk
        if state is None:
            return False
        trailing_stop = state.highest_price - state.trail_offset
        effective_stop = max(state.stop_price, trailing_stop)
        if low <= effective_stop or high >= state.take_profit_price:
            self._long_risk = None
            return True
        state.highest_price = max(state.highest_price, high)
        return False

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

    def _has_open_long(self) -> bool:
        return bool(
            self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _exit_long(self) -> None:
        self._long_risk = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._exit_long()
        if in_position:
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self._exit_long()
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._long_risk = None
        self._exit_pending = False
