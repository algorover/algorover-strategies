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
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-crossover-smart-r2r"


def crossover_signal(
    previous_fast: float,
    previous_medium: float,
    fast: float,
    medium: float,
    slow: float,
    open_price: float,
    close: float,
) -> int:
    """Return 1 for long, -1 for short, and 0 when no source signal fires."""
    crossed_above = previous_fast <= previous_medium and fast > medium
    crossed_below = previous_fast >= previous_medium and fast < medium
    if crossed_above and close > slow and close > open_price:
        return 1
    if crossed_below and close < slow and close < open_price:
        return -1
    return 0


def protective_prices(
    direction: int,
    reference_close: float,
    stop_loss_percentage: float,
    take_profit_percentage: float,
) -> tuple[float, float]:
    """Return the source stop and target prices based on the signal-bar close."""
    if direction not in (-1, 1):
        raise ValueError("Direction must be either 1 or -1")
    if reference_close <= 0.0:
        raise ValueError("Reference close must be positive")
    if direction > 0:
        return (
            reference_close * (1.0 - stop_loss_percentage),
            reference_close * (1.0 + take_profit_percentage),
        )
    return (
        reference_close * (1.0 + stop_loss_percentage),
        reference_close * (1.0 - take_profit_percentage),
    )


def break_even_trigger_price(
    entry_price: float,
    stop_loss_percentage: float,
    fixed_risk_reward: float,
) -> float:
    """Return the long-only break-even activation price from the source flow."""
    if entry_price <= 0.0:
        raise ValueError("Entry price must be positive")
    return entry_price * (1.0 + stop_loss_percentage * fixed_risk_reward)


class TripleEmaCrossoverSmartR2RConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the triple EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 8
    medium_ema_period: PositiveInt = 21
    slow_ema_period: PositiveInt = 89
    fixed_risk_reward: PositiveFloat = 1.0
    stop_loss_percentage: PositiveFloat = 0.001
    take_profit_percentage: PositiveFloat = 0.0025
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00090078


class TripleEmaCrossoverSmartR2R(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 477611.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 SOL
    order maps to order_fraction 0.00075065 of initial_capital 100000 at leverage 1
    (median SOL daily close 75.065, 2026-05-22..2026-08-20). The source reduce-only
    stop-market and take-profit limit (sized to the actual position) remain the loss
    exit, including the long break-even move. A position found without working exits
    (e.g. after a restart) gets them rebuilt from the actual average entry
    (``avg_px_open``); a position without a strategy record is cancelled and closed
    through a reduce-only latch. A reversal cancels the exits, closes reduce-only first
    and opens the new side only after ``on_position_closed`` proves the account flat
    with nothing pending (the source reversed in one order). ``on_stop`` also closes the
    position reduce-only.
    """

    def __init__(self, config: TripleEmaCrossoverSmartR2RConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_percentage < 1.0:
            raise ValueError("stop_loss_percentage must be at least 0.0001 and below 1")
        if not 0.0 < config.take_profit_percentage < 1.0:
            raise ValueError("take_profit_percentage must be below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.medium_ema = ExponentialMovingAverage(config.medium_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.previous_fast: float | None = None
        self.previous_medium: float | None = None
        self.entry_order: Order | None = None
        self.stop_order: Order | None = None
        self.target_order: Order | None = None
        self.pending_direction = 0
        self.pending_stop_price = 0.0
        self.pending_target_price = 0.0
        self.entry_price = 0.0
        self.break_even_active = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        direction = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        elif (
            in_position
            and self.entry_order is None
            and not self._has_pending()
            and not self._rebuild_protection(is_long=is_long)
        ):
            self._latch_exit(True)
            return
        if direction is None:
            return
        self._move_long_stop_to_break_even(bar.high.as_double())
        if direction != 0:
            self._submit_entry(direction, bar.close.as_double())

    def _advance(self, bar: Bar) -> int | None:
        """Update the EMAs; return the source direction (0 = none) once warm."""
        previous_fast = self.previous_fast
        previous_medium = self.previous_medium
        self._update_indicators(bar.close.as_double())
        if (
            previous_fast is None
            or previous_medium is None
            or not self.fast_ema.initialized
            or not self.medium_ema.initialized
            or not self.slow_ema.initialized
        ):
            return None
        return crossover_signal(
            previous_fast,
            previous_medium,
            self.fast_ema.value,
            self.medium_ema.value,
            self.slow_ema.value,
            bar.open.as_double(),
            bar.close.as_double(),
        )

    def _update_indicators(self, close: float) -> None:
        """Update all EMAs while retaining values needed for crossover detection."""
        self.fast_ema.update_raw(close)
        self.medium_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.previous_fast = self.fast_ema.value
        self.previous_medium = self.medium_ema.value

    def _submit_entry(self, direction: int, reference_close: float) -> bool:
        """Open when flat; against an open position close first and defer the entry."""
        if self.entry_order is not None or self._has_pending_orders():
            return False

        net_position = float(self.portfolio.net_position(self.config.instrument_id))
        if (direction > 0 and net_position > 0.0) or (
            direction < 0 and net_position < 0.0
        ):
            return False

        self._cancel_protective_orders()
        if net_position != 0.0 or not self._is_flat():
            self._deferred_entry = (direction, reference_close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return False
        return self._open(direction, reference_close)

    def _open(self, direction: int, reference_close: float) -> bool:
        quantity = self._qty(reference_close)
        if quantity is None:
            return False
        self.pending_direction = direction
        self.pending_stop_price, self.pending_target_price = protective_prices(
            direction,
            reference_close,
            self.config.stop_loss_percentage,
            self.config.take_profit_percentage,
        )
        self.entry_order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(self.entry_order)
        return True

    def _submit_protective_orders(self, quantity) -> None:
        """Submit the reduce-only stop and target sized to the actual position."""
        assert self.instrument is not None
        exit_side = OrderSide.SELL if self.pending_direction > 0 else OrderSide.BUY
        self.stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(self.pending_stop_price),
            reduce_only=True,
        )
        self.target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(self.pending_target_price),
            reduce_only=True,
        )
        self.submit_order(self.stop_order)
        self.submit_order(self.target_order)

    def _position_record(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _rebuild_protection(self, *, is_long: bool) -> bool:
        """Re-arm the source percent exits from the actual average entry."""
        position = self._position_record()
        if position is None:
            return False
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return False
        self.pending_direction = 1 if is_long else -1
        self.entry_price = entry
        self.break_even_active = False
        self.pending_stop_price, self.pending_target_price = protective_prices(
            self.pending_direction,
            entry,
            self.config.stop_loss_percentage,
            self.config.take_profit_percentage,
        )
        self._submit_protective_orders(position.quantity)
        return True

    def _move_long_stop_to_break_even(self, high: float) -> None:
        """Apply the source's reachable break-even branch, which is long-only."""
        if (
            self.pending_direction <= 0
            or self.entry_price <= 0.0
            or self.break_even_active
            or self.stop_order is None
            or high
            < break_even_trigger_price(
                self.entry_price,
                self.config.stop_loss_percentage,
                self.config.fixed_risk_reward,
            )
        ):
            return

        self.cancel_order(self.stop_order)
        assert self.instrument is not None
        quantity = self.stop_order.quantity
        self.stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=self.instrument.make_price(self.entry_price),
            reduce_only=True,
        )
        self.submit_order(self.stop_order)
        self.break_even_active = True

    def _has_pending(self) -> bool:
        """Any working or in-flight order of this strategy (protective orders included)."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _cancel_protective_orders(self) -> None:
        for order in (self.stop_order, self.target_order):
            if order is not None and not order.is_closed:
                self.cancel_order(order)
        self.stop_order = None
        self.target_order = None

    def on_order_filled(self, event) -> None:
        """Install exits after entry fills and cancel the sibling after an exit."""
        if self.entry_order is not None and event.client_order_id == self.entry_order.client_order_id:
            self.entry_price = event.last_px.as_double()
            self.entry_order = None
            self.break_even_active = False
            position = self._position_record()
            self._submit_protective_orders(position.quantity if position is not None else event.last_qty)
            return

        stop_filled = (
            self.stop_order is not None
            and event.client_order_id == self.stop_order.client_order_id
        )
        target_filled = (
            self.target_order is not None
            and event.client_order_id == self.target_order.client_order_id
        )
        if stop_filled or target_filled:
            sibling = self.target_order if stop_filled else self.stop_order
            if sibling is not None and not sibling.is_closed:
                self.cancel_order(sibling)
            self.stop_order = None
            self.target_order = None
            self.entry_price = 0.0
            self.pending_direction = 0
            self.break_even_active = False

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, reference_close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(direction, reference_close)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self.previous_fast = None
        self.previous_medium = None
        self.entry_order = None
        self.stop_order = None
        self.target_order = None
        self.pending_direction = 0
        self.pending_stop_price = 0.0
        self.pending_target_price = 0.0
        self.entry_price = 0.0
        self.break_even_active = False
        self._exit_pending = False
        self._deferred_entry = None
