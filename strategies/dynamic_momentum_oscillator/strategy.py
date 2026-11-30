from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-momentum-oscillator"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


class DynamicMomentumOscillatorStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the daily Dynamic Momentum Oscillator migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    oscillator_length: PositiveInt = 10
    moving_average_length: PositiveInt = 20
    high_band: float = 77.0
    low_band: float = 23.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009008


class DynamoSignalState:
    """Calculate the source oscillator and return its persistent direction."""

    def __init__(
        self,
        oscillator_length: int,
        moving_average_length: int,
        high_band: float,
        low_band: float,
        reverse: bool,
    ) -> None:
        self.oscillator_length = oscillator_length
        self.moving_average_length = moving_average_length
        self.high_band = high_band
        self.low_band = low_band
        self.reverse = reverse
        self._highs: deque[float] = deque(maxlen=oscillator_length)
        self._lows: deque[float] = deque(maxlen=oscillator_length)
        self._oscillators: deque[float] = deque(maxlen=oscillator_length)
        self._oscillator_averages: deque[float] = deque(maxlen=moving_average_length)
        self.lowest_average: float | None = None
        self.highest_average: float | None = None
        self.value: float | None = None
        self.direction = 0

    def update(self, high: float, low: float, close: float) -> int | None:
        """Consume one bar and return -1, 0, or 1 once all windows are ready."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self.oscillator_length:
            return None

        highest_high = max(self._highs)
        lowest_low = min(self._lows)
        price_range = highest_high - lowest_low
        if price_range == 0.0:
            return None

        oscillator = 100.0 * (close - lowest_low) / price_range
        self._oscillators.append(oscillator)
        if len(self._oscillators) < self.oscillator_length:
            return None

        oscillator_average = sum(self._oscillators) / self.oscillator_length
        self._oscillator_averages.append(oscillator_average)
        self.lowest_average = (
            oscillator_average
            if self.lowest_average is None
            else min(self.lowest_average, oscillator_average)
        )
        self.highest_average = (
            oscillator_average
            if self.highest_average is None
            else max(self.highest_average, oscillator_average)
        )
        if len(self._oscillator_averages) < self.moving_average_length:
            return None

        moving_average = sum(self._oscillator_averages) / self.moving_average_length
        midpoint = (self.lowest_average + self.highest_average) / 2.0
        self.value = midpoint - (moving_average - oscillator_average)
        if self.value > self.high_band:
            self.direction = 1
        elif self.value < self.low_band:
            self.direction = -1

        if self.reverse:
            return -self.direction
        return self.direction

    def reset(self) -> None:
        """Clear all rolling windows, extrema, and persistent signal state."""
        self._highs.clear()
        self._lows.clear()
        self._oscillators.clear()
        self._oscillator_averages.clear()
        self.lowest_average = None
        self.highest_average = None
        self.value = None
        self.direction = 0


class DynamicMomentumOscillatorStrategy(Strategy):
    """Hold or reverse a position according to the source Dynamo direction.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. A reversal closes the open side reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders (the source used one double-size netting order). The added
    ``stop_loss_pct`` loss exit (not in the source) is checked on completed bars from the
    actual average fill and latches a reduce-only exit until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size``; close-then-open reversal; stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicMomentumOscillatorStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal = DynamoSignalState(
            oscillator_length=config.oscillator_length,
            moving_average_length=config.moving_average_length,
            high_band=config.high_band,
            low_band=config.low_band,
            reverse=config.reverse,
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

        target_direction = self._update_signal(bar)
        blocked, is_long, is_short = self._guard(bar)
        if blocked or target_direction is None:
            return
        side = (
            OrderSide.BUY if target_direction == 1
            else OrderSide.SELL if target_direction == -1 else None
        )
        self._route(side, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _route(self, side: OrderSide | None, close: float, *, is_long: bool, is_short: bool) -> None:
        """Enter when flat; for an opposite side close reduce-only first and defer the entry."""
        if side is None or self._has_pending():
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _guard(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Run the stop/latch path. Returns (blocked, is_long, is_short)."""
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return True, is_long, is_short
            return False, False, False
        return False, is_long, is_short

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _update_signal(self, bar: Bar) -> int | None:
        """Return the updated persistent direction, or None during warm-up."""
        return self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal.reset()
