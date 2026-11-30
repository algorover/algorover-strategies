from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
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


STRATEGY_SLUG = "dynamic-trend-momentum-crossover"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def signal_action(
    previous_short_ema: float,
    previous_long_ema: float,
    short_ema: float,
    long_ema: float,
    macd: float,
    macd_signal: float,
    position: str,
) -> str | None:
    """Return the FMZ action for the current completed bar and position."""
    crossed_up = crossover(previous_short_ema, previous_long_ema, short_ema, long_ema)
    crossed_down = crossunder(previous_short_ema, previous_long_ema, short_ema, long_ema)
    if crossed_up and macd > macd_signal:
        return "ENTER_LONG"
    if crossed_down and macd < macd_signal:
        return "ENTER_SHORT"
    if position == "LONG" and (crossed_down or macd < macd_signal):
        return "EXIT_LONG"
    if position == "SHORT" and (crossed_up or macd > macd_signal):
        return "EXIT_SHORT"
    return None


class _Macd:
    """Calculate PineScript-compatible EMA MACD values from bar closes."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class DynamicTrendMomentumCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual-EMA and MACD crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 12
    long_ema_length: PositiveInt = 26
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicTrendMomentumCrossover(Strategy):
    """Bar-based migration of FMZ strategy 483121.

    Opening bracket orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. A confirmed opposite cross cancels the resting
    brackets, closes reduce-only and opens only after ``on_position_closed`` proves the
    account flat with no pending orders. Besides the resting reduce-only stop, a completed
    bar beyond ``stop_loss_pct`` from the actual average fill latches an exit (cancel open
    orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, bar-close stop backstop,
    close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicTrendMomentumCrossoverConfig) -> None:
        super().__init__(config)
        if config.short_ema_length >= config.long_ema_length:
            raise ValueError("Short EMA length must be less than long EMA length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be positive")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.short_ema = ExponentialMovingAverage(config.short_ema_length)
        self.long_ema = ExponentialMovingAverage(config.long_ema_length)
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.previous_short_ema: float | None = None
        self.previous_long_ema: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.short_ema.update_raw(close)
        self.long_ema.update_raw(close)
        self.macd.update_raw(close)
        if not self.short_ema.initialized or not self.long_ema.initialized or not self.macd.initialized:
            return

        previous_short = self.previous_short_ema
        previous_long = self.previous_long_ema
        self.previous_short_ema = self.short_ema.value
        self.previous_long_ema = self.long_ema.value
        if not trade or previous_short is None or previous_long is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position = self._position()
        if self._exit_pending:
            if self._latch_exit(position != "FLAT"):
                return
            position = "FLAT"
        if position != "FLAT":
            entry = self._average_entry()
            if entry is None or self.stop_loss_hit(
                long=position == "LONG", high=bar.high.as_double(), low=bar.low.as_double(),
                average_entry=entry, stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                # Stop backstop, or a net position without a strategy position record.
                self._latch_exit(True)
                return
        action = signal_action(
            previous_short,
            previous_long,
            self.short_ema.value,
            self.long_ema.value,
            self.macd.line,
            self.macd.signal.value,
            position,
        )
        if action is None:
            return
        if action == "ENTER_LONG":
            self._reverse_or_enter(OrderSide.BUY, close, position)
        elif action == "ENTER_SHORT":
            self._reverse_or_enter(OrderSide.SELL, close, position)
        else:
            self._latch_exit(True)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _reverse_or_enter(self, order_side: OrderSide, close: float, position: str) -> None:
        if (order_side == OrderSide.BUY and position == "LONG") or (
            order_side == OrderSide.SELL and position == "SHORT"
        ):
            return
        self.cancel_all_orders(self.config.instrument_id)
        if position != "FLAT":
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (order_side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(order_side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _enter(self, order_side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        quantity = self._quantity(close)
        if quantity is None:
            return
        if order_side == OrderSide.BUY:
            stop_price = close * (1.0 - self.config.stop_loss_pct / 100.0)
            take_price = close * (1.0 + self.config.take_profit_pct / 100.0)
        else:
            stop_price = close * (1.0 + self.config.stop_loss_pct / 100.0)
            take_price = close * (1.0 - self.config.take_profit_pct / 100.0)
        try:
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
                sl_trigger_price=self.instrument.make_price(stop_price),
                tp_price=self.instrument.make_price(take_price),
            )
        except ValueError as exc:
            self.log.warning(f"Unable to create entry bracket: {exc}")
            return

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    @staticmethod
    def stop_loss_hit(
        *, long: bool, high: float, low: float, average_entry: float, stop_loss_pct: float,
    ) -> bool:
        """Return whether a completed bar reached the percent stop from the average fill."""
        if long:
            return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_ema.reset()
        self.long_ema.reset()
        self.macd.reset()
        self.previous_short_ema = None
        self.previous_long_ema = None
        self._exit_pending = False
        self._deferred_entry = None
