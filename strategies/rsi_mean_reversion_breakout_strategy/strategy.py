from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class MeanReversionSetup:
    """Return the completed-bar setup and its source entry and stop prices."""

    is_setup: bool
    entry_trigger: float | None
    initial_stop: float | None


class MeanReversionSetupDetector:
    """Evaluate the source rolling-low, range, and close-location conditions."""

    def __init__(
        self,
        lookback: int = 10,
        close_threshold: float = 0.75,
        tick_size: float = 0.01,
    ) -> None:
        if lookback < 1:
            raise ValueError("lookback must be positive")
        if not 0.0 <= close_threshold <= 1.0:
            raise ValueError("close_threshold must be between zero and one")
        if tick_size <= 0.0:
            raise ValueError("tick_size must be positive")
        self.lookback = lookback
        self.close_threshold = close_threshold
        self.tick_size = tick_size
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._ranges: deque[float] = deque(maxlen=lookback)

    def update(self, high: float, low: float, close: float) -> MeanReversionSetup:
        """Append one completed bar and return the source setup decision."""
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        current_range = high - low
        self._highs.append(high)
        self._lows.append(low)
        self._ranges.append(current_range)
        if len(self._lows) < self.lookback or current_range == 0.0:
            return MeanReversionSetup(False, None, None)

        is_period_low = low == min(self._lows)
        is_largest_range = current_range == max(self._ranges)
        close_location = (close - low) / current_range
        is_top_quartile = close_location >= self.close_threshold
        if not (is_period_low and is_largest_range and is_top_quartile):
            return MeanReversionSetup(False, None, None)
        return MeanReversionSetup(True, high + self.tick_size, low)

    def reset(self) -> None:
        """Clear all rolling source values."""
        self._highs.clear()
        self._lows.clear()
        self._ranges.clear()


STRATEGY_SLUG = "rsi-mean-reversion-breakout-strategy"


class RsiMeanReversionBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 474066 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 10
    close_threshold: PositiveFloat = 0.75
    tick_size: PositiveFloat = 0.01
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00465


class RsiMeanReversionBreakout(Strategy):
    """Preserve the source long breakout entry and rising-low protective stop.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (the legacy fixed 1 ETH maps to
    ``order_fraction`` at venue leverage 10) for the resting stop-market entry, counted as
    reserved exposure; the reduce-only stop now covers the actual position quantity, and a
    stop that cannot be built closes the position. After a restart the stop is rebuilt at
    the current bar low (source rule for a position without a stop level).
    """

    def __init__(self, config: RsiMeanReversionBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        self.instrument: Instrument | None = None
        self.detector = MeanReversionSetupDetector(
            lookback=config.lookback,
            close_threshold=float(config.close_threshold),
            tick_size=float(config.tick_size),
        )
        self._entry_order: Any | None = None
        self._stop_order: Any | None = None
        self._stop_loss: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        setup = self.detector.update(high, low, close)
        if not allow_orders:
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            self._cancel_if_open(self._entry_order)
            self._entry_order = None
            if self._stop_loss is None:
                self._stop_loss = low
            else:
                self._stop_loss = max(self._stop_loss, low)
            self._replace_stop_order(self._stop_loss)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            return

        self._cancel_if_open(self._stop_order)
        self._stop_order = None
        if setup.is_setup:
            assert setup.entry_trigger is not None
            assert setup.initial_stop is not None
            self._stop_loss = setup.initial_stop
            self._replace_entry_order(setup.entry_trigger)

    def _replace_entry_order(self, trigger: float) -> None:
        """Replace the persistent Pine entry ID when a newer setup appears.

        The replacement is sized through the Runtime exposure snapshot, which still counts the
        cancelled entry while its cancel is pending (the envelope covers both).
        """
        assert self.instrument is not None
        self._cancel_if_open(self._entry_order)
        self._entry_order = None
        try:
            trigger_price = self.instrument.make_price(trigger)
        except ValueError:
            self.log.warning("Entry parameters violate instrument precision")
            return
        quantity = self._qty(float(trigger_price))
        if quantity is None:
            return
        self._entry_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=False,
        )
        self.submit_order(self._entry_order)

    def _replace_stop_order(self, stop_loss: float) -> None:
        """Replace the reduce-only stop for the actual position after the source raises it."""
        assert self.instrument is not None
        self._cancel_if_open(self._stop_order)
        self._stop_order = None
        position_quantity = sum(
            float(position.quantity)
            for position in self.cache.positions_open(instrument_id=self.config.instrument_id)
        )
        if position_quantity <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(position_quantity)
            trigger_price = self.instrument.make_price(stop_loss)
        except ValueError:
            # Never hold the position without its protective stop.
            self.log.warning("Stop parameters violate instrument precision; closing reduce-only")
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self.submit_order(self._stop_order)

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

    def _cancel_if_open(self, order: Any | None) -> None:
        if order is not None and order.is_open:
            self.cancel_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.detector.reset()
        self._entry_order = None
        self._stop_order = None
        self._stop_loss = None
