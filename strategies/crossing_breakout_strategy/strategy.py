from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy


def percent_change_signal(
    *,
    previous_close: float,
    current_close: float,
    up_or_down: bool,
    percent_input: float,
) -> bool:
    """Return the FMZ completed-bar percentage-change condition."""
    if previous_close <= 0.0:
        raise ValueError("previous_close must be positive")
    ratio = current_close / previous_close
    change = ratio - 1.0 if up_or_down else 1.0 - ratio
    return change >= percent_input / 100.0


@dataclass(frozen=True)
class SignalUpdate:
    """Return structure for one completed source-bar state transition."""

    signal: bool
    bars_since_signal: int | None
    exit_due: bool


class PercentChangeState:
    """Track the previous close and Pine ``barssince`` exit timing."""

    def __init__(
        self,
        *,
        up_or_down: bool,
        percent_input: float,
        close_position_days: int,
    ) -> None:
        self.up_or_down = up_or_down
        self.percent_input = percent_input
        self.close_position_days = close_position_days
        self.previous_close: float | None = None
        self.bars_since_signal: int | None = None

    def update(self, close: float) -> SignalUpdate:
        """Consume one close and return its signal and exit state."""
        if self.previous_close is None:
            self.previous_close = close
            return SignalUpdate(False, None, False)

        signal = percent_change_signal(
            previous_close=self.previous_close,
            current_close=close,
            up_or_down=self.up_or_down,
            percent_input=self.percent_input,
        )
        self.previous_close = close
        if signal:
            self.bars_since_signal = 0
        elif self.bars_since_signal is not None:
            self.bars_since_signal += 1
        return SignalUpdate(
            signal=signal,
            bars_since_signal=self.bars_since_signal,
            exit_due=self.bars_since_signal == self.close_position_days,
        )


class CrossingBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_or_short: bool = True
    up_or_down: bool = True
    percent_input: PositiveFloat = 4.5
    close_position_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 1


class CrossingBreakoutStrategy(Strategy):
    """Trade daily percentage-change signals with the FMZ holding lifecycle.

    Pine historical execution evaluates this source on completed daily bars.
    A new qualifying bar resets ``barssince`` even when pyramiding prevents an
    additional entry, so repeated signals extend the existing position life.
    """

    def __init__(self, config: CrossingBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self._held_bars = 0
        self._validate_config()
        self._state = PercentChangeState(
            up_or_down=config.up_or_down,
            percent_input=config.percent_input,
            close_position_days=config.close_position_days,
        )

    def _validate_config(self) -> None:
        if self.config.order_fraction > 1.0:
            raise ValueError("order_fraction must not exceed 1")
        if self.config.bar_type.spec.timedelta != timedelta(days=1):
            raise ValueError("bar_type must use one-day bars")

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
            self._state.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type:
            return

        update = self._state.update(bar.close.as_double())
        if self._holding_limit_reached():
            return
        if update.signal and self.portfolio.is_flat(self.config.instrument_id):
            self._submit_entry(bar)
        if update.exit_due and not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_entry(self, bar: Bar) -> None:
        if (self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)):
            return
        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if self.config.long_or_short else OrderSide.SELL,
            quantity=quantity,
        ))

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
                strategy_slug="crossing-breakout-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="crossing-breakout-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._state = PercentChangeState(
            up_or_down=self.config.up_or_down,
            percent_input=self.config.percent_input,
            close_position_days=self.config.close_position_days,
        )
