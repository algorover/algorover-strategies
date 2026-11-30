from __future__ import annotations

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
from nautilus_trader.model.events import PositionChanged
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-indicator-smart-crossing-trading-system-with-dynamic-stop-loss-c80069f5"


class DualEmaDynamicStopsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    stop_loss_percent: PositiveFloat = 5.0
    take_profit_percent: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaDynamicStops(Strategy):
    """Trade EMA crossovers with entry-relative stop-loss and take-profit exits.

    A bullish crossover flips a short position to long, while a bearish crossover
    flips a long position to short. Exit thresholds use the filled position's
    average open price and the source percentages. Bar high and low values determine
    whether an active threshold was touched.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A flip closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with
    no pending orders. A touched stop/target (or a position without a tracked entry
    price) cancels open orders and closes reduce-only through a persistent latch until
    flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replaces
    notional_fraction of account balance), close-then-open flip, reduce-only exits
    and exit latch.
    """

    def __init__(self, config: DualEmaDynamicStopsConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if not 0.1 <= config.stop_loss_percent <= 20.0:
            raise ValueError("stop_loss_percent must be between 0.1 and 20")
        if config.take_profit_percent > 50.0:
            raise ValueError("take_profit_percent must be <= 50")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start, None, 0, None, None)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar.close.as_double())
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and (
            self._entry_price is None
            or self.exit_touched(
                is_long=is_long,
                is_short=is_short,
                entry_price=self._entry_price,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                stop_loss_percent=float(self.config.stop_loss_percent),
                take_profit_percent=float(self.config.take_profit_percent),
            )
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_signal and not is_long:
            self._flip_to(OrderSide.BUY, close, in_position)
        elif short_signal and not is_short:
            self._flip_to(OrderSide.SELL, close, in_position)

    def _flip_to(self, side: OrderSide, price: float, in_position: bool) -> None:
        """Close the opposite position first; open only once actually flat."""
        if in_position:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._entry_price = float(event.avg_px_open)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_position_changed(self, event: PositionChanged) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._entry_price = float(event.avg_px_open)

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = None
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Update both EMAs and return ``(bullish_cross, bearish_cross)``."""
        previous_fast = self._prev_fast
        previous_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        bullish_cross = bearish_cross = False
        if self._fast.initialized and self._slow.initialized:
            fast_value = float(self._fast.value)
            slow_value = float(self._slow.value)
            if previous_fast is not None and previous_slow is not None:
                bullish_cross = previous_fast <= previous_slow and fast_value > slow_value
                bearish_cross = previous_fast >= previous_slow and fast_value < slow_value
            self._prev_fast = fast_value
            self._prev_slow = slow_value
        return bullish_cross, bearish_cross

    @staticmethod
    def exit_touched(
        *,
        is_long: bool,
        is_short: bool,
        entry_price: float,
        high: float,
        low: float,
        stop_loss_percent: float,
        take_profit_percent: float,
    ) -> bool:
        """Return whether the bar touched either exit threshold for the position."""
        stop_fraction = stop_loss_percent / 100.0
        take_fraction = take_profit_percent / 100.0
        if is_long:
            return low <= entry_price * (1.0 - stop_fraction) or high >= entry_price * (
                1.0 + take_fraction
            )
        if is_short:
            return high >= entry_price * (1.0 + stop_fraction) or low <= entry_price * (
                1.0 - take_fraction
            )
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._entry_price = None
        self._exit_pending = False
        self._deferred_entry = None
