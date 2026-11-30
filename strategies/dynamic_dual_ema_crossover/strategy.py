from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_above(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> bool:
    """Return whether the fast EMA crossed strictly above the slow EMA."""
    return previous_fast <= previous_slow and current_fast > current_slow


def long_exit_levels(
    reference_price: float,
    take_profit_multiplier: float,
    stop_loss_multiplier: float,
) -> tuple[float, float]:
    """Return the take-profit and stop-loss prices derived from a signal close."""
    return (
        reference_price * take_profit_multiplier,
        reference_price * stop_loss_multiplier,
    )


STRATEGY_SLUG = "dynamic-dual-ema-crossover"


class DynamicDualEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only dual EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 20
    slow_ema_period: PositiveInt = 50
    take_profit_multiplier: PositiveFloat = 1.3
    stop_loss_multiplier: PositiveFloat = 0.95
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class DynamicDualEmaCrossover(Strategy):
    """Enter long on a completed-bar EMA crossover and exit at fixed price levels.

    Exit levels use the crossover bar close, matching the source strategy. Completed
    bar highs and lows detect whether either resting exit level was reached.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot; no account balance is read. The source stop/target
    exit (or a long position without exit levels, e.g. after a restart) closes
    reduce-only and latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (notional_fraction of
    account balance replaced by order_fraction of initial_capital x leverage) and exit
    latch.
    """

    def __init__(self, config: DynamicDualEmaCrossoverConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._entry_reference = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if self.config.take_profit_multiplier <= 1.0:
            raise ValueError("take_profit_multiplier must be greater than 1")
        if self.config.stop_loss_multiplier >= 1.0:
            raise ValueError("stop_loss_multiplier must be less than 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")

        required = self.config.bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}, but at least {required} is required")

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        indicators_ready = self.fast_ema.initialized and self.slow_ema.initialized
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value
        self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._long_exit_hit(bar)):
            if self._latch_exit(is_long):
                return
            is_long = False
        if not indicators_ready or self._has_pending():
            return

        if is_long:
            return
        if self.portfolio.is_net_short(self.config.instrument_id):
            self.log.error("Unexpected short position detected")
            return

        self._reset_exit_levels()
        if crossed_above(
            previous_fast,
            previous_slow,
            self.fast_ema.value,
            self.slow_ema.value,
        ):
            self._enter_long(bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _long_exit_hit(self, bar: Bar) -> bool:
        """Source stop/target touch; missing levels fail closed."""
        if self._take_profit_price <= 0.0 or self._stop_loss_price <= 0.0:
            return True
        return (
            bar.high.as_double() >= self._take_profit_price
            or bar.low.as_double() <= self._stop_loss_price
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _enter_long(self, reference_price: float) -> None:
        quantity = self._qty(reference_price)
        if quantity is None:
            return

        self._entry_reference = reference_price
        self._take_profit_price, self._stop_loss_price = long_exit_levels(
            reference_price,
            self.config.take_profit_multiplier,
            self.config.stop_loss_multiplier,
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _reset_exit_levels(self) -> None:
        self._entry_reference = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._reset_exit_levels()
        self._exit_pending = False
