from __future__ import annotations

from datetime import timedelta
from enum import Enum

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


class SignalDirection(Enum):
    """Represent the direction emitted by a completed source bar."""

    LONG = "long"
    SHORT = "short"


def divergence_direction(high: float, low: float, ema: float) -> SignalDirection | None:
    """Return the literal Pine signal direction for a divergence bar."""
    if high < ema and low < ema:
        return SignalDirection.LONG
    if high > ema and low > ema:
        return SignalDirection.SHORT
    return None


def bracket_prices(
    direction: SignalDirection,
    high: float,
    low: float,
    target_multiplier: float,
) -> tuple[float, float]:
    """Return stop-loss and take-profit prices for the divergence bar."""
    candle_size = high - low
    if candle_size <= 0.0:
        raise ValueError("The bar high must be above its low")
    if direction is SignalDirection.LONG:
        return low, high + candle_size * target_multiplier
    return high, low - candle_size * target_multiplier


STRATEGY_SLUG = "five-ema-instant-divergence-breakout"


class FiveEmaInstantDivergenceBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the five-EMA instant divergence strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 5
    target_multiplier: PositiveFloat = 3.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00224
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class FiveEmaInstantDivergenceBreakout(Strategy):
    """Migrate the completed-bar behavior of FMZ strategy 482778.

    Opening brackets are sized only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the legacy fixed 1 ETH maps to ``order_fraction``).
    The source candle-extreme stop and fixed-multiple target stay as resting reduce-only
    exits sized from the actual position. An opposite signal cancels exits and closes
    reduce-only first; the new bracket is submitted only from ``on_position_closed`` once
    flat with nothing pending. A position without live protective orders (for example
    after a restart) is closed through a persistent reduce-only exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    actual-position protective quantities and unprotected-position exit latch.
    """

    def __init__(self, config: FiveEmaInstantDivergenceBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.protective_orders: list[Order] = []
        self._exit_pending = False
        self._deferred_entry: tuple[SignalDirection, float, float, float] | None = None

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
            self.ema.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.ema.update_raw(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._unprotected()):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self.ema.initialized:
            return

        direction = divergence_direction(high, low, self.ema.value)
        if direction is None:
            return

        if (direction is SignalDirection.LONG and is_long) or (
            direction is SignalDirection.SHORT and is_short
        ):
            self._replace_protective_orders(direction, high, low)
            return
        if in_position:
            # Close the opposite side first; the new bracket opens only once flat.
            self._deferred_entry = (direction, high, low, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return

        self._submit_bracket(direction, high, low, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.protective_orders = []
        if self._deferred_entry is None:
            return
        direction, high, low, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_bracket(direction, high, low, close)

    def _unprotected(self) -> bool:
        """Return True when an open position has no live resting stop order."""
        return not any(
            order.order_type == OrderType.STOP_MARKET
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        ) and not self._has_pending_orders(inflight_only=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.protective_orders = []
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self, *, inflight_only: bool = False) -> bool:
        inflight = self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if inflight_only:
            return bool(inflight)
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or inflight
        )

    def _submit_bracket(
        self, direction: SignalDirection, high: float, low: float, price: float,
    ) -> None:
        assert self.instrument is not None
        try:
            stop_loss, take_profit = bracket_prices(
                direction,
                high,
                low,
                self.config.target_multiplier,
            )
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Unable to create the bracket: {exc}")
            return
        quantity = self._qty(price)
        if quantity is None:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=(
                OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL
            ),
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_price=target_price,
            sl_trigger_price=stop_price,
        )
        self.protective_orders = list(order_list.orders[1:])

    def _replace_protective_orders(
        self,
        direction: SignalDirection,
        high: float,
        low: float,
    ) -> None:
        """Replace exits when Pine updates strategy.exit for the open entry."""
        assert self.instrument is not None
        position = self._open_position()
        if position is None:
            return
        try:
            stop_loss, take_profit = bracket_prices(
                direction,
                high,
                low,
                self.config.target_multiplier,
            )
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Unable to replace protective orders: {exc}")
            return

        self.cancel_all_orders(self.config.instrument_id)
        exit_side = OrderSide.SELL if direction is SignalDirection.LONG else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            price=target_price,
            reduce_only=True,
        )
        self.protective_orders = [stop_order, target_order]
        self.submit_order_list(self.order_factory.create_list(self.protective_orders))

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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

    def on_order_filled(self, event) -> None:
        """Cancel the sibling exit after a replacement protective order fills."""
        if not any(order.client_order_id == event.client_order_id for order in self.protective_orders):
            return
        for order in self.protective_orders:
            if order.client_order_id != event.client_order_id and order.is_open:
                self.cancel_order(order)
        self.protective_orders = []

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.protective_orders = []
        self._exit_pending = False
        self._deferred_entry = None
