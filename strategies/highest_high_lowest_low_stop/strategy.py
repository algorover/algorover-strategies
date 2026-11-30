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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "highest-high-lowest-low-stop"


def close_sequence_signal(closes: list[float]) -> OrderSide | None:
    """Return the source direction after four strictly monotonic closes."""
    if len(closes) < 4:
        return None
    recent = closes[-4:]
    if recent[3] > recent[2] > recent[1] > recent[0]:
        return OrderSide.BUY
    if recent[3] < recent[2] < recent[1] < recent[0]:
        return OrderSide.SELL
    return None


def trailing_stop(
    highs: list[float],
    lows: list[float],
    *,
    is_long: bool,
    highest_lookback: int,
    lowest_lookback: int,
) -> float | None:
    """Return the stop from completed bars, excluding the current source bar."""
    lookback = lowest_lookback if is_long else highest_lookback
    values = lows if is_long else highs
    if len(values) <= lookback:
        return None
    completed = values[-lookback - 1 : -1]
    return min(completed) if is_long else max(completed)


class HighestHighLowestLowStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the monotonic-close entry and extreme-price stop strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    highest_lookback: PositiveInt = 20
    lowest_lookback: PositiveInt = 20
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767


class HighestHighLowestLowStop(Strategy):
    """Faithful bar-based migration of FMZ strategy 395962.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot; ``order_fraction`` replaces the
    legacy fixed 1 BTC quantity. Entries wait until the stop lookback is available so
    every position gets its resting reduce-only extreme-price stop. The stop covers
    the actual position quantity, is re-adopted from the cache after a restart and is
    rebuilt from completed bars; when no stop can be computed, or a completed bar
    closes through the stop level, open orders are cancelled and the position is
    closed reduce-only through a persistent latch until actually flat with nothing
    pending. No entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (fixed 1 BTC → order
    fraction), actual-quantity stop, restart stop adoption and exit latch.
    """

    def __init__(self, config: HighestHighLowestLowStopConfig) -> None:
        super().__init__(config)
        if config.highest_lookback < 2 or config.lowest_lookback < 2:
            raise ValueError("Lookback periods must be at least 2")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        history_size = max(config.highest_lookback, config.lowest_lookback) + 1
        self.instrument: Instrument | None = None
        self.bars: deque[Bar] = deque(maxlen=max(history_size, 4))
        self.stop_order: Order | None = None
        self._exit_pending = False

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
            self.bars.append(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self.bars.append(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position:
            stop_price = self._stop_price(is_long=is_long)
            close = bar.close.as_double()
            if stop_price is None or (close <= stop_price if is_long else close >= stop_price):
                # Unprotectable (no stop history, e.g. after a restart) or already through
                # the level: close now instead of resting an invalid stop.
                self._latch_exit(True)
                return
            self._sync_stop(stop_price, is_long=is_long)
            return

        self._clear_stale_stop()
        if self._has_orders():
            return
        side = close_sequence_signal([item.close.as_double() for item in self.bars])
        if side is None or self._stop_price(is_long=side == OrderSide.BUY) is None:
            return
        self._submit_entry(side, bar.close.as_double())

    def _stop_price(self, *, is_long: bool) -> float | None:
        return trailing_stop(
            [item.high.as_double() for item in self.bars],
            [item.low.as_double() for item in self.bars],
            is_long=is_long,
            highest_lookback=self.config.highest_lookback,
            lowest_lookback=self.config.lowest_lookback,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.stop_order = None
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_orders():
            return True
        self._exit_pending = False
        return False

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return sum(abs(float(position.quantity)) for position in positions)

    def _adopt_stop(self) -> None:
        """Re-adopt a resting reduce-only stop from the cache (e.g. after a restart)."""
        if self.stop_order is not None and self.stop_order.is_open:
            return
        self.stop_order = None
        for order in self.cache.orders_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            if order.order_type == OrderType.STOP_MARKET and order.is_reduce_only:
                self.stop_order = order
                return

    def _sync_stop(self, stop_price: float, *, is_long: bool) -> None:
        assert self.instrument is not None
        try:
            trigger_price = self.instrument.make_price(stop_price)
            quantity = self.instrument.make_qty(self._position_quantity(), round_down=True)
        except ValueError:
            self.log.warning("Calculated stop or position quantity is outside instrument limits")
            self._latch_exit(True)
            return
        if float(quantity) <= 0.0:
            self._latch_exit(True)
            return

        self._adopt_stop()
        if self.stop_order is not None:
            if self.stop_order.trigger_price != trigger_price or self.stop_order.quantity != quantity:
                self.modify_order(self.stop_order, quantity=quantity, trigger_price=trigger_price)
            return
        if self._has_orders():
            # An unrecognised order is still working; do not stack a second reduce-only order.
            return

        self.stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if is_long else OrderSide.BUY,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self.submit_order(self.stop_order)

    def _clear_stale_stop(self) -> None:
        if self.stop_order is not None and self.stop_order.is_open:
            self.cancel_order(self.stop_order)
        self.stop_order = None

    def _has_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending(self) -> bool:
        return self._has_orders()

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
        if event.instrument_id == self.config.instrument_id:
            self._clear_stale_stop()

    def on_stop(self) -> None:
        self._clear_stale_stop()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bars.clear()
        self.stop_order = None
        self._exit_pending = False
