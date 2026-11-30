from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType, PositionSide
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _SignalSnapshot:
    """Return the confirmed levels and the two Pine-compatible cross signals."""

    support: float | None
    resistance: float | None
    long_signal: bool
    short_signal: bool


class _PivotSignalTracker:
    """Confirm symmetric high/low pivots and forward-fill their price levels."""

    def __init__(self, length: int, distance_pct: float) -> None:
        self.length = length
        self.distance_pct = distance_pct
        self._highs: deque[float] = deque(maxlen=2 * length + 1)
        self._lows: deque[float] = deque(maxlen=2 * length + 1)
        self._previous_close: float | None = None
        self.support: float | None = None
        self.resistance: float | None = None

    def update(self, high: float, low: float, close: float) -> _SignalSnapshot:
        previous_support = self.support
        previous_resistance = self.resistance
        previous_close = self._previous_close

        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            highs = list(self._highs)
            lows = list(self._lows)
            center = self.length
            if highs[center] == max(highs):
                self.resistance = highs[center]
            if lows[center] == min(lows):
                self.support = lows[center]

        near_support = self._is_near(close, self.support)
        near_resistance = self._is_near(close, self.resistance)
        long_cross = (
            self.support is not None
            and previous_support is not None
            and previous_close is not None
            and close > self.support
            and previous_close <= previous_support
        )
        short_cross = (
            self.resistance is not None
            and previous_resistance is not None
            and previous_close is not None
            and close < self.resistance
            and previous_close >= previous_resistance
        )
        self._previous_close = close
        return _SignalSnapshot(
            support=self.support,
            resistance=self.resistance,
            long_signal=near_support and long_cross,
            short_signal=near_resistance and short_cross,
        )

    def _is_near(self, close: float, level: float | None) -> bool:
        if level is None:
            return False
        distance = self.distance_pct / 100.0
        return level * (1.0 - distance) <= close <= level * (1.0 + distance)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self.support = None
        self.resistance = None


def _protection_prices(
    entry_price: float,
    *,
    is_long: bool,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> tuple[float, float]:
    """Return stop-loss and take-profit prices anchored to the average fill."""

    if is_long:
        return (
            entry_price * (1.0 - stop_loss_pct / 100.0),
            entry_price * (1.0 + take_profit_pct / 100.0),
        )
    return (
        entry_price * (1.0 + stop_loss_pct / 100.0),
        entry_price * (1.0 - take_profit_pct / 100.0),
    )


STRATEGY_SLUG = "dynamic-support-resistance-pivot"


class DynamicSupportResistancePivotConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_length: PositiveInt = 2
    support_resistance_distance_pct: PositiveFloat = 0.4
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 26.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00076


class DynamicSupportResistancePivot(Strategy):
    """Trade confirmed pivot crosses with fill-anchored stop and profit orders.

    The source uses one-day bars, symmetric two-bar pivot confirmation, and
    TradingView crossover/crossunder semantics against forward-filled levels.
    A later short block takes precedence if both entry conditions occur.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A flip closes
    reduce-only first and opens only once flat with no working orders. Stop and
    take-profit orders are reduce-only and use the actual opened quantity.

    Restart protection (2026-09-26): every live bar, a net position without an open
    (or in-flight) reduce-only stop gets its stop and target re-submitted from the
    cached position's ``avg_px_open`` with ``stop_loss_pct`` / ``take_profit_pct``;
    without a single strategy position record, or when that stop is already crossed,
    the position is closed through a reduce-only exit latch that blocks entries until
    flat with nothing pending.
    """

    def __init__(self, config: DynamicSupportResistancePivotConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._signals = _PivotSignalTracker(
            length=int(config.pivot_length),
            distance_pct=float(config.support_resistance_distance_pct),
        )
        self._pending_flip_side: OrderSide | None = None
        self._last_close: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._update_signals(bar, trade=True)

    def _update_signals(self, bar: Bar, *, trade: bool) -> None:
        snapshot = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        self._last_close = bar.close.as_double()
        if not trade or self._restart_guard(self._last_close) or self._has_entry_pending():
            return

        # Pine evaluates the short entry after the long entry on the same bar.
        desired_side = (
            OrderSide.SELL
            if snapshot.short_signal
            else OrderSide.BUY if snapshot.long_signal else None
        )
        if desired_side is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_positioned = (desired_side == OrderSide.BUY and is_long) or (
            desired_side == OrderSide.SELL and is_short
        )
        if already_positioned:
            return
        if is_long or is_short:
            self._pending_flip_side = desired_side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(desired_side)

    def _has_entry_pending(self) -> bool:
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(not order.is_reduce_only for order in orders)

    def _submit_entry(self, side: OrderSide) -> None:
        assert self.instrument is not None
        if self._last_close is None:
            return
        quantity = self._qty(self._last_close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        self._submit_protection(
            event.side == PositionSide.LONG, event.quantity, float(event.avg_px_open),
        )

    def _submit_protection(self, is_long: bool, quantity, entry_price: float) -> None:
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        stop_value, profit_value = _protection_prices(
            entry_price,
            is_long=is_long,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        )
        stop_price = self.instrument.make_price(stop_value)
        profit_price = self.instrument.make_price(profit_value)
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
            tags=["STOP_LOSS"],
        )
        profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=profit_price,
            reduce_only=True,
            post_only=False,
            tags=["TAKE_PROFIT"],
        )
        self.submit_order(stop_order)
        self.submit_order(profit_order)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return False
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if any(
            order.is_reduce_only
            and order.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
            for order in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        stop, _ = _protection_prices(
            entry,
            is_long=is_long,
            stop_loss_pct=float(self.config.stop_loss_pct),
            take_profit_pct=float(self.config.take_profit_pct),
        )
        if close <= stop if is_long else close >= stop:
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        self._submit_protection(is_long, positions[0].quantity, entry)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._pending_flip_side = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self.cache.orders_open(
            instrument_id=instrument_id, strategy_id=self.id,
        ) or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._try_pending_flip()

    def on_order_canceled(self, event) -> None:
        self._try_pending_flip()

    def _try_pending_flip(self) -> None:
        """Open the flip side only once flat with no working orders."""
        desired_side = self._pending_flip_side
        if desired_side is None or self.instrument is None:
            return
        instrument_id = self.config.instrument_id
        if not self.portfolio.is_flat(instrument_id):
            return
        if self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return
        self._pending_flip_side = None
        self._submit_entry(desired_side)

    def on_stop(self) -> None:
        self._pending_flip_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._pending_flip_side = None
        self._last_close = None
        self._exit_pending = False
        self._signals.reset()
