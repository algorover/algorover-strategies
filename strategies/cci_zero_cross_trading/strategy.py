from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

from nautilus_trader.config import PositiveFloat
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def pine_cci(values: tuple[float, ...] | list[float]) -> float | None:
    """Return Pine-compatible CCI for one complete HLC3 window."""

    if not values:
        return None
    average = fmean(values)
    mean_deviation = fmean(abs(value - average) for value in values)
    if mean_deviation <= 1e-12:
        return 0.0
    return (values[-1] - average) / (0.015 * mean_deviation)


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Return Pine crossover semantics for a constant level."""

    return previous is not None and previous <= level and current > level


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Return Pine crossunder semantics for a constant level."""

    return previous is not None and previous >= level and current < level


def source_entry_action(
    previous_cci: float | None,
    current_cci: float,
    oversold_level: float,
    overbought_level: float,
) -> OrderSide | None:
    """Return the single source entry side for the completed bar, if any."""

    if crossed_above(previous_cci, current_cci, oversold_level):
        return OrderSide.BUY
    if crossed_below(previous_cci, current_cci, overbought_level):
        return OrderSide.SELL
    return None


def stop_is_active(order_side: OrderSide, market_price: float, trigger_price: float) -> bool:
    """Return whether a Pine stop-entry condition is already active."""

    if order_side == OrderSide.BUY:
        return market_price >= trigger_price
    return market_price <= trigger_price


class CciZeroCrossTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 434612."""

    instrument_id: InstrumentId
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    bar_type: BarType
    cci_length: PositiveInt = 20
    oversold_level: float = -100.0
    overbought_level: float = 100.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 20


class CciZeroCrossTrading(Strategy):
    """Daily CCI threshold-crossing strategy migrated from FMZ 434612.

    The Pine source names a zero-crossing strategy, but its executable entry
    conditions cross -100 upward for long orders and +100 downward for short
    orders. Its ``stop`` arguments are entry trigger prices, not protective
    exits. Each trigger order remains active until the next completed bar, when
    the source cancels it unless a fresh one-bar crossing submits a replacement.
    """

    def __init__(self, config: CciZeroCrossTradingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")
        self.instrument: Instrument | None = None
        self._typical_prices: deque[float] = deque(maxlen=config.cci_length)
        self._previous_cci: float | None = None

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
            value = self._update_cci(data)
            if value is not None:
                # Retain the final warm-up value for the first live crossover.
                self._previous_cci = value

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        current_cci = self._update_cci(bar)
        if current_cci is None:
            return

        # Pine cancels each untriggered entry on the bar after its crossing.
        self.cancel_all_orders(self.config.instrument_id)
        action = source_entry_action(
            self._previous_cci,
            current_cci,
            self.config.oversold_level,
            self.config.overbought_level,
        )
        self._previous_cci = current_cci
        if action is None or self._already_positioned(action):
            return
        self._submit_source_entry(action, bar.close.as_double())

    def _update_cci(self, bar: Bar) -> float | None:
        """Append HLC3 and return CCI, or ``None`` during warm-up."""

        typical_price = (
            bar.high.as_double() + bar.low.as_double() + bar.close.as_double()
        ) / 3.0
        self._typical_prices.append(typical_price)
        if len(self._typical_prices) < self.config.cci_length:
            return None
        return pine_cci(tuple(self._typical_prices))

    def _already_positioned(self, order_side: OrderSide) -> bool:
        if order_side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _entry_quantity(self, order_side: OrderSide, price: float):
        """Return managed quantity, doubling target size when reversing a net position."""
        reverses_position = (
            order_side == OrderSide.BUY
            and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            order_side == OrderSide.SELL
            and self.portfolio.is_net_long(self.config.instrument_id)
        )
        multiplier = 2.0 if reverses_position else 1.0
        return self._managed_quantity(price, strategy_size_multiplier=multiplier)


    def _submit_source_entry(self, order_side: OrderSide, market_price: float) -> None:
        """Submit an immediate or one-bar stop entry matching the Pine order."""

        assert self.instrument is not None
        trigger_value = (
            self.config.oversold_level
            if order_side == OrderSide.BUY
            else self.config.overbought_level
        )
        try:
            quantity = self._entry_quantity(order_side, market_price)
            if stop_is_active(order_side, market_price, trigger_value):
                order = self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=order_side,
                    quantity=quantity,
                )
            else:
                order = self.order_factory.stop_market(
                    instrument_id=self.config.instrument_id,
                    order_side=order_side,
                    quantity=quantity,
                    trigger_price=self.instrument.make_price(trigger_value),
                )
        except ValueError as exc:
            self.log.error(f"Entry order rejected by instrument precision: {exc}")
            return
        self.submit_order(order)

    def _managed_quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="cci-zero-cross-trading", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-zero-cross-trading", instrument_id=str(self.config.instrument_id),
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
        self._typical_prices.clear()
        self._previous_cci = None
