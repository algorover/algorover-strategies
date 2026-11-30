from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-channel-trend-tracking-strategy"


class DonchianChannelTrendTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Donchian stop-entry strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    long_upper_length: PositiveInt = 20
    long_lower_length: PositiveInt = 10
    short_upper_length: PositiveInt = 10
    short_lower_length: PositiveInt = 20
    can_enter_long: bool = True
    can_enter_short: bool = False
    use_atr_stop: bool = False
    atr_period: PositiveInt = 20
    atr_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.045


class DonchianChannelTrendTrackingStrategy(Strategy):
    """Maintain next-bar stop entries and exits from completed daily bars.

    Pine evaluates the rolling channels on the completed bar and places stop
    orders for subsequent price movement. Updating the working orders after
    each bar preserves that timing and avoids using the current bar as a fill.

    Managed runtime contract: while flat, each enabled side rests one opening
    stop order sized by the shared capital-fraction decision against the
    Runtime exposure snapshot (resting entries count as reserved opening
    exposure; with both sides enabled the second leg is sized with the first
    reserved). An existing entry stop is moved with ``modify_order`` instead of
    cancel-and-replace, so a canceled order is never double counted. While in a
    position, entry stops are canceled and one reduce-only exit stop sized from
    the actual position rests at the channel (or ATR) level. If a completed bar
    breaches that level while the position is still open, the strategy cancels
    open orders and closes reduce-only through a latch that repeats until the
    account is actually flat with no pending orders.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed
    ``order_quantity`` 1 ETH replaced by ``order_fraction``), modify-in-place
    entry stops, position-sized reduce-only exits, stop-breach latch.
    """

    def __init__(self, config: DonchianChannelTrendTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        legs = int(config.can_enter_long) + int(config.can_enter_short)
        if config.order_fraction * max(legs, 1) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x enabled entry sides exceeds exposure envelope")
        maximum_length = max(
            config.long_upper_length,
            config.long_lower_length,
            config.short_upper_length,
            config.short_lower_length,
        )
        self.instrument: Instrument | None = None
        self._highs: deque[float] = deque(maxlen=maximum_length)
        self._lows: deque[float] = deque(maxlen=maximum_length)
        self._previous_close: float | None = None
        self._atr_value: float | None = None
        self._atr_seed: list[float] = []
        self._exit_level: float | None = None
        self._exit_pending = False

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        channels = self._update_indicators(bar)
        if channels is None:
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        level = self._exit_level
        breached = level is not None and (
            (is_long and bar.low.as_double() <= level)
            or (is_short and bar.high.as_double() >= level)
        )
        if self._exit_pending or breached:
            # The resting stop should have closed the position; close it at market instead.
            if self._latch_exit():
                return
            is_long = is_short = False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return

        long_upper, long_lower, short_upper, short_lower = channels

        if is_long:
            self.cancel_all_orders(instrument_id)
            stop = long_lower
            if self.config.use_atr_stop and self._atr_value is not None:
                stop = max(stop, bar.open.as_double() - self.config.atr_multiplier * self._atr_value)
            self._submit_exit_stop(OrderSide.SELL, stop)
            return

        if is_short:
            self.cancel_all_orders(instrument_id)
            stop = short_upper
            if self.config.use_atr_stop and self._atr_value is not None:
                stop = min(stop, bar.open.as_double() + self.config.atr_multiplier * self._atr_value)
            self._submit_exit_stop(OrderSide.BUY, stop)
            return

        self._exit_level = None
        entries = self._working_entries()
        for order in self._open_orders():
            # Leftover exits or duplicate entries: only one working entry per enabled side.
            if order not in entries.values():
                self.cancel_order(order)
        for side, enabled, price in (
            (OrderSide.BUY, self.config.can_enter_long, long_upper),
            (OrderSide.SELL, self.config.can_enter_short, short_lower),
        ):
            order = entries.get(side)
            if not enabled:
                if order is not None:
                    self.cancel_order(order)
                continue
            if order is not None:
                self._move_entry_stop(order, price)
            else:
                self._submit_entry_stop(side, price)

    def _update_indicators(
        self,
        bar: Bar,
    ) -> tuple[float, float, float, float] | None:
        """Update rolling state and return the four source channel values when ready."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._update_atr(high, low, close)

        required = max(
            self.config.long_upper_length,
            self.config.long_lower_length,
            self.config.short_upper_length,
            self.config.short_lower_length,
        )
        if len(self._highs) < required:
            return None
        highs = list(self._highs)
        lows = list(self._lows)
        return (
            max(highs[-self.config.long_upper_length :]),
            min(lows[-self.config.long_lower_length :]),
            max(highs[-self.config.short_upper_length :]),
            min(lows[-self.config.short_lower_length :]),
        )

    def _update_atr(self, high: float, low: float, close: float) -> None:
        """Apply Pine-compatible true range with Wilder RMA smoothing."""
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.config.atr_period:
                self._atr_value = sum(self._atr_seed) / self.config.atr_period
            return
        self._atr_value = (
            self._atr_value * (self.config.atr_period - 1) + true_range
        ) / self.config.atr_period

    def _open_orders(self) -> list:
        """Working orders, excluding ones already being canceled."""
        return [
            order
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if not order.is_pending_cancel
        ]

    def _working_entries(self) -> dict:
        """Return one working opening stop per side; duplicates are left for cancellation."""
        entries: dict = {}
        for order in self._open_orders():
            if not order.is_reduce_only and order.side not in entries:
                entries[order.side] = order
        return entries

    def _submit_entry_stop(self, side: OrderSide, price: float) -> None:
        """Submit a last-price opening stop sized by the shared managed decision."""
        assert self.instrument is not None
        trigger_price = self.instrument.make_price(price)
        quantity = self._quantity(float(trigger_price))
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=trigger_price,
                trigger_type=TriggerType.LAST_PRICE,
                time_in_force=TimeInForce.GTC,
                reduce_only=False,
            ),
        )

    def _move_entry_stop(self, order, price: float) -> None:
        """Move a working entry trigger; the quantity and its reservation are unchanged."""
        assert self.instrument is not None
        trigger_price = self.instrument.make_price(price)
        if order.trigger_price != trigger_price:
            self.modify_order(order, trigger_price=trigger_price)

    def _submit_exit_stop(self, side: OrderSide, price: float) -> None:
        """Submit a reduce-only last-price stop for the actual open position."""
        assert self.instrument is not None
        quantity = self._position_quantity()
        if quantity is None:
            return
        trigger_price = self.instrument.make_price(price)
        self._exit_level = float(trigger_price)
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=trigger_price,
                trigger_type=TriggerType.LAST_PRICE,
                time_in_force=TimeInForce.GTC,
                reduce_only=True,
            ),
        )

    def _position_quantity(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        assert self.instrument is not None
        return self.instrument.make_qty(sum(float(position.quantity) for position in positions))

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._exit_level = None
        return False


    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_level = None
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._atr_value = None
        self._atr_seed.clear()
