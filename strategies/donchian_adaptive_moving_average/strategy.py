from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-adaptive-moving-average"


class DonchianAdaptiveMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_period: PositiveInt = 20
    short_period: PositiveInt = 5
    band_factor: PositiveFloat = 1.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ChannelSignals(NamedTuple):
    enter_long: bool
    enter_short: bool
    exit_long: bool
    exit_short: bool


class _SignalEngine:
    """Compute signals against the preceding bar's averages and range band."""

    def __init__(self, long_period: int, short_period: int, band_factor: float) -> None:
        self.long_period = long_period
        self.short_period = short_period
        self.band_factor = band_factor
        self._closes: deque[float] = deque(maxlen=long_period)
        self._true_ranges: deque[float] = deque(maxlen=long_period)
        self._previous_close: float | None = None

    def advance(self, high: float, low: float, close: float) -> ChannelSignals:
        signals = ChannelSignals(False, False, False, False)
        if len(self._closes) == self.long_period and len(self._true_ranges) == self.long_period:
            long_average = sum(self._closes) / self.long_period
            short_average = sum(list(self._closes)[-self.short_period :]) / self.short_period
            band = sum(self._true_ranges) / self.long_period * self.band_factor
            above_long = close > long_average + band
            above_short = close > short_average + band
            below_long = close < long_average - band
            below_short = close < short_average - band
            signals = ChannelSignals(
                enter_long=above_long and above_short,
                enter_short=below_long and below_short,
                exit_long=below_long or below_short,
                exit_short=above_long or above_short,
            )

        previous_close = self._previous_close
        true_high = max(high, previous_close) if previous_close is not None else high
        true_low = min(low, previous_close) if previous_close is not None else low
        self._true_ranges.append(true_high - true_low)
        self._closes.append(close)
        self._previous_close = close
        return signals

    def reset(self) -> None:
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close = None


class DonchianAdaptiveMovingAverage(Strategy):
    """Trade dual moving-average breakouts with an average true-range band.

    FMZ strategy 442387 evaluates daily closes against the prior bar's long and
    short simple moving averages plus or minus the prior average true-range band.
    An opposite breakout reverses the position, while crossing either opposing
    boundary closes the current position. The source defines no separate stop-loss
    or take-profit order; the opposing-boundary close is the strategy's risk exit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 1.0 maps to ``order_fraction``
    1.0 at leverage 1 with envelope 1.0). An opposite breakout closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. A
    boundary exit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(self, config: DonchianAdaptiveMovingAverageConfig) -> None:
        super().__init__(config)
        if int(config.short_period) > int(config.long_period):
            raise ValueError("short_period must be less than or equal to long_period")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(
            long_period=int(config.long_period),
            short_period=int(config.short_period),
            band_factor=float(config.band_factor),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if signals.enter_long and not is_long:
            self._open_or_reverse(OrderSide.BUY, close, in_position=is_short)
        elif signals.enter_short and not is_short:
            self._open_or_reverse(OrderSide.SELL, close, in_position=is_long)
        elif (is_long and signals.exit_long) or (is_short and signals.exit_short):
            self._latch_exit(True)

    def _open_or_reverse(self, side: OrderSide, close: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> ChannelSignals:
        return self._signals.advance(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
