from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-adaptive-trend-trading-strategy"


class DynamicAdaptiveTrendTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 10
    slow_period: PositiveInt = 20
    stop_loss_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class DynamicAdaptiveTrendTradingStrategy(Strategy):
    """Trade the executable FMZ dual-SMA crossover with a fixed signal-bar stop.

    FMZ strategy 444006 runs on one-hour bars. It enters long when SMA(10)
    crosses above SMA(20), enters short on the inverse cross, and reverses on an
    opposite signal. The stop is two percent from the signal-bar close. The Pine
    trailing-close calls target nonexistent entry IDs, so they have no trading
    effect and are intentionally omitted here.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite cross cancels the resting stop, closes the
    open position reduce-only and defers the new entry until the account is flat with no
    open or in-flight orders (checked on position close and on order cancel). A
    same-side cross while already positioned does not add. A position found without any
    resting stop or in-flight order is closed through a persistent reduce-only exit latch.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    unprotected-position exit latch.
    """

    def __init__(self, config: DynamicAdaptiveTrendTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.stop_loss_percent >= 100.0:
            raise ValueError("stop_loss_percent must be less than 100")
        if config.stop_loss_percent < 0.1:
            raise ValueError("stop_loss_percent must be at least 0.1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_period))
        self._slow = SimpleMovingAverage(int(config.slow_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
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
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._has_any_orders()
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if long_signal == short_signal or self._has_pending():
            return
        side = OrderSide.BUY if long_signal else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter_with_stop(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        if event.instrument_id == self.config.instrument_id:
            self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        if self._deferred_entry is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_any_orders():
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        self._enter_with_stop(side, price)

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
        if self._has_any_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_any_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        """Advance both SMAs and return ``(long_signal, short_signal)``."""
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)

        long_signal = short_signal = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            current_fast = float(self._fast.value)
            current_slow = float(self._slow.value)
            long_signal = previous_fast <= previous_slow and current_fast > current_slow
            short_signal = previous_fast >= previous_slow and current_fast < current_slow

        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = float(self._fast.value)
            self._previous_slow = float(self._slow.value)
        return long_signal, short_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_with_stop(self, side: OrderSide, signal_close: float) -> None:
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        stop_fraction = float(self.config.stop_loss_percent) / 100.0
        stop_raw = (
            signal_close * (1.0 - stop_fraction)
            if side == OrderSide.BUY
            else signal_close * (1.0 + stop_fraction)
        )
        stop_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=stop_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop_raw),
                reduce_only=True,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
