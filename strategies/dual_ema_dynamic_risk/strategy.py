from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_crossover_signal(
    *,
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> str | None:
    """Return ``LONG`` or ``EXIT`` for a completed-bar EMA crossover."""
    if previous_fast <= previous_slow and current_fast > current_slow:
        return "LONG"
    if previous_fast >= previous_slow and current_fast < current_slow:
        return "EXIT"
    return None


def should_exit_long(
    *,
    close: float,
    entry_reference: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    bearish_crossover: bool,
) -> bool:
    """Evaluate the source strategy's close-based long exit conditions."""
    if bearish_crossover:
        return True
    if min(close, entry_reference) <= 0.0:
        return False
    stop_level = entry_reference * (1.0 - stop_loss_pct / 100.0)
    target_level = entry_reference * (1.0 + take_profit_pct / 100.0)
    return close <= stop_level or close >= target_level


STRATEGY_SLUG = "dual-ema-dynamic-risk"


class DualEmaDynamicRiskConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only dual EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 20
    slow_ema_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 2.5
    take_profit_pct: PositiveFloat = 4.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaDynamicRisk(Strategy):
    """Trade completed-bar EMA crossovers with close-based risk exits.

    Stop and target levels use the signal bar close, matching the persistent
    entry reference assigned by the source strategy when a long signal occurs.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. Every exit (stop, target, bearish
    crossover, or a long position without an entry reference) cancels open
    orders and closes reduce-only through a persistent latch until the account
    is actually flat with no pending orders.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replaces
    notional_fraction of account balance), exit latch.
    """

    def __init__(self, config: DualEmaDynamicRiskConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._entry_reference = 0.0
        self._exit_pending = False

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= self.config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required = self.config.bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}, but {required} is required")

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

        previously_ready = self.fast_ema.initialized and self.slow_ema.initialized
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value
        self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if not previously_ready or self._has_pending_orders():
            return

        signal = ema_crossover_signal(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            current_fast=self.fast_ema.value,
            current_slow=self.slow_ema.value,
        )
        close = bar.close.as_double()
        if in_position:
            # A position without an entry reference (or a short) is closed rather than held.
            if not is_long or self._entry_reference <= 0.0 or should_exit_long(
                close=close,
                entry_reference=self._entry_reference,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
                bearish_crossover=signal == "EXIT",
            ):
                self._latch_exit(True)
            return

        self._entry_reference = 0.0
        if signal == "LONG":
            self._enter_long(close)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _enter_long(self, signal_close: float) -> None:
        quantity = self._position_quantity(signal_close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_reference = signal_close
        self.submit_order(order)

    def _position_quantity(self, price: float):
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._entry_reference = 0.0
        self._exit_pending = False
