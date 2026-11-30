from __future__ import annotations

from datetime import UTC
from datetime import datetime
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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-momentum"


def double_ema_value(first_ema: float, second_ema: float) -> float:
    """Return Pine's double-smoothed EMA value, ``2 * EMA - EMA(EMA)``."""
    return 2.0 * first_ema - second_ema


def triple_cross_direction(
    previous_fast: float,
    previous_standard: float,
    previous_slow: float,
    fast: float,
    standard: float,
    slow: float,
) -> int:
    """Return 1 or -1 only when fast DEMA crosses both slower DEMAs together."""
    crosses_above = (
        previous_fast <= previous_standard
        and fast > standard
        and previous_fast <= previous_slow
        and fast > slow
    )
    if crosses_above:
        return 1

    crosses_below = (
        previous_fast >= previous_standard
        and fast < standard
        and previous_fast >= previous_slow
        and fast < slow
    )
    return -1 if crosses_below else 0


def session_permissions(
    bar_open: datetime,
    trade_london: bool,
    trade_new_york: bool,
) -> tuple[bool, bool]:
    """Return London and New York permissions for a UTC bar-open timestamp."""
    if bar_open.tzinfo is None:
        raise ValueError("Bar-open timestamp must be timezone-aware")
    utc_time = bar_open.astimezone(UTC).time()
    london = trade_london and 3 <= utc_time.hour < 11
    new_york = trade_new_york and 8 <= utc_time.hour < 16
    return london, new_york


def protective_prices(
    entry_price: float,
    price_increment: float,
    direction: int,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices for a filled entry."""
    if entry_price <= 0.0 or price_increment <= 0.0:
        raise ValueError("Entry price and price increment must be positive")
    if direction not in (-1, 1):
        raise ValueError("Direction must be -1 or 1")
    take_profit = entry_price + direction * take_profit_ticks * price_increment
    stop_loss = entry_price - direction * stop_loss_ticks * price_increment
    return take_profit, stop_loss


class TripleEmaMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 25
    standard_period: PositiveInt = 50
    slow_period: PositiveInt = 100
    take_profit_ticks: PositiveInt = 50
    stop_loss_ticks: PositiveInt = 100
    trade_london: bool = True
    trade_new_york: bool = True
    risk_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00180156


class TripleEmaMomentum(Strategy):
    """Trade simultaneous triple-DEMA crosses during the two source sessions.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 SOL
    order maps to order_fraction 0.0015013 of initial_capital 50000 at leverage 1
    (median SOL daily close 75.065, 2026-05-22..2026-08-20). The source reduce-only
    tick-distance take-profit limit and stop-market, placed from the actual average
    entry and sized to the actual position, remain the loss exit. A position found
    without working exits (e.g. after a restart) gets them rebuilt from ``avg_px_open``;
    a position without a strategy record is cancelled and closed through a reduce-only
    latch. A reversal cancels the exits, closes reduce-only first and opens the new side
    only after ``on_position_closed`` proves the account flat with nothing pending (the
    source traded the signed delta in one order). ``on_stop`` also closes the position
    reduce-only.
    """

    def __init__(self, config: TripleEmaMomentumConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        periods = (config.fast_period, config.standard_period, config.slow_period)
        self._first_emas = [ExponentialMovingAverage(period) for period in periods]
        self._second_emas = [ExponentialMovingAverage(period) for period in periods]
        self._previous_demas: tuple[float, float, float] | None = None
        self._pending_direction: int | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self._entry_order_ids: set[str] = set()
        self._exit_order_ids: set[str] = set()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def _update_demas(self, close: float) -> tuple[float, float, float] | None:
        """Update the six EMA states and return three initialized DEMA values."""
        for first, second in zip(self._first_emas, self._second_emas, strict=True):
            first.update_raw(close)
            second.update_raw(first.value)
        if not all(ema.initialized for ema in (*self._first_emas, *self._second_emas)):
            return None
        return tuple(
            double_ema_value(first.value, second.value)
            for first, second in zip(self._first_emas, self._second_emas, strict=True)
        )

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar) or data.bar_type != self.signal_bar_type:
            return
        demas = self._update_demas(data.close.as_double())
        if demas is not None:
            self._previous_demas = demas

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._pending_direction is not None and not self._has_pending():
            # The entry is no longer working (filled, rejected or cancelled).
            self._pending_direction = None
            self._entry_order_ids.clear()

        demas = self._update_demas(bar.close.as_double())
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif in_position and not self._has_pending() and not self._rebuild_protection():
            self._latch_exit(True)
            return

        if demas is None:
            return
        previous = self._previous_demas
        self._previous_demas = demas
        if previous is None or self._pending_direction is not None:
            return

        direction = triple_cross_direction(*previous, *demas)
        bar_open = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC) - timedelta(
            minutes=15
        )
        london, new_york = session_permissions(
            bar_open,
            self.config.trade_london,
            self.config.trade_new_york,
        )
        if direction == 0 or not (london or new_york):
            return
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (direction, close)
            self.cancel_all_orders(trade_id)
            self._exit_order_ids.clear()
            self.close_all_positions(trade_id, reduce_only=True)
        elif not self._has_pending():
            self._open(direction, close)

    def _open(self, direction: int, price: float) -> bool:
        """Submit the sized market entry for the source direction."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
            quantity=quantity,
        )
        self._pending_direction = direction
        self._entry_order_ids.add(str(order.client_order_id))
        self.submit_order(order)
        return True

    def _position_record(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _rebuild_protection(self) -> bool:
        """Re-arm the source tick-distance exits from the actual average entry."""
        position = self._position_record()
        if position is None or float(position.avg_px_open) <= 0.0:
            return False
        direction = 1 if position.is_long else -1
        try:
            self._submit_protection(float(position.avg_px_open), direction, position.quantity)
        except ValueError:
            return False
        return True

    def _submit_protection(self, entry_price: float, direction: int, quantity) -> None:
        """Submit reduce-only profit and stop orders from the actual average entry."""
        assert self.instrument is not None
        take_profit, stop_loss = protective_prices(
            entry_price,
            self.instrument.price_increment.as_double(),
            direction,
            self.config.take_profit_ticks,
            self.config.stop_loss_ticks,
        )
        side = OrderSide.SELL if direction > 0 else OrderSide.BUY
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=self.instrument.make_price(take_profit),
            reduce_only=True,
        )
        stop_loss_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_loss),
            reduce_only=True,
        )
        self._exit_order_ids = {
            str(take_profit_order.client_order_id),
            str(stop_loss_order.client_order_id),
        }
        self.submit_order(take_profit_order)
        self.submit_order(stop_loss_order)

    def on_order_filled(self, event) -> None:
        """Attach protection once an entry is fully filled; cancel siblings after an exit."""
        client_order_id = str(event.client_order_id)
        if client_order_id in self._exit_order_ids:
            self._exit_order_ids.discard(client_order_id)
            self.cancel_all_orders(self.config.instrument_id)
            self._exit_order_ids.clear()
            return

        if client_order_id not in self._entry_order_ids:
            return
        order = self.cache.order(event.client_order_id)
        if order is not None and not order.is_closed:
            return  # partial fill: protect the whole position once the entry completes
        self._entry_order_ids.discard(client_order_id)
        direction = self._pending_direction
        self._pending_direction = None
        position = self._position_record()
        if direction is None or position is None:
            return
        self._submit_protection(float(position.avg_px_open), direction, position.quantity)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(direction, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        for ema in (*self._first_emas, *self._second_emas):
            ema.reset()
        self._previous_demas = None
        self._pending_direction = None
        self._exit_pending = False
        self._deferred_entry = None
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
