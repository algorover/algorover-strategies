from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math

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
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import OrderRejected
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "swing-hull-rsi-ema"


def _pine_round(value: float) -> int:
    """Round a positive number as Pine v2 does for indicator lengths."""
    return max(1, math.floor(value + 0.5))


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a WMA with the greatest weight on the newest observation."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def exponential_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible EMA seeded by the first complete simple average."""
    if length < 1:
        raise ValueError("EMA length must be positive")
    if len(values) < length:
        return None
    result = sum(values[:length]) / length
    alpha = 2.0 / (length + 1.0)
    for value in values[length:]:
        result = alpha * value + (1.0 - alpha) * result
    return result


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the source HMA built from two inner WMAs and one outer WMA."""
    if length < 1:
        raise ValueError("Hull length must be positive")
    half_length = _pine_round(length / 2.0)
    outer_length = _pine_round(math.sqrt(length))
    required = length + outer_length - 1
    if len(values) < required:
        return None
    differences: list[float] = []
    for end in range(len(values) - outer_length + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        if half is None or full is None:
            return None
        differences.append(2.0 * half - full)
    return weighted_moving_average(differences, outer_length)


def relative_strength_index(values: list[float], length: int) -> float | None:
    """Return RSI using Pine's Wilder moving averages of gains and losses."""
    if length < 1:
        raise ValueError("RSI length must be positive")
    if len(values) <= length:
        return None
    changes = [current - previous for previous, current in zip(values, values[1:])]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = sum(gains[:length]) / length
    average_loss = sum(losses[:length]) / length
    for gain, loss in zip(gains[length:], losses[length:]):
        average_gain = (average_gain * (length - 1) + gain) / length
        average_loss = (average_loss * (length - 1) + loss) / length
    if average_loss == 0.0:
        return 100.0 if average_gain > 0.0 else 50.0
    return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


@dataclass(frozen=True)
class SwingSignal:
    """Describe entry and named-position exit conditions for one completed bar."""

    entry_side: str | None
    close_long: bool
    close_short: bool


def evaluate_entry(
    *,
    close: float,
    previous_close: float,
    current_hull: float,
    previous_hull: float,
    current_fast: float,
    previous_fast: float,
    current_slow: float,
) -> str | None:
    """Return the source entry side without simplifying its asymmetric rules."""
    if current_hull > previous_hull:
        return "LONG" if close < current_fast and previous_close > previous_fast else None
    return "SHORT" if close < current_slow and previous_close > previous_fast else None


class SwingHullRsiEmaSignal:
    """Evaluate the original HMA direction, EMA entry, and RSI exit rules."""

    def __init__(
        self,
        *,
        period: int,
        rsi_length: int,
        over_sold: float,
        over_bought: float,
        fast_length: int,
        slow_length: int,
    ) -> None:
        self.period = period
        self.rsi_length = rsi_length
        self.over_sold = over_sold
        self.over_bought = over_bought
        self.fast_length = fast_length
        self.slow_length = slow_length
        self.closes: list[float] = []
        self.previous_rsi: float | None = None

    def update(self, close: float) -> SwingSignal:
        """Append a completed close and return the conditions formed on that bar."""
        self.closes.append(close)
        values = self.closes
        rsi = relative_strength_index(values, self.rsi_length)
        close_long = (
            rsi is not None
            and self.previous_rsi is not None
            and self.previous_rsi <= self.over_sold
            and rsi > self.over_sold
        )
        close_short = (
            rsi is not None
            and self.previous_rsi is not None
            and self.previous_rsi >= self.over_bought
            and rsi < self.over_bought
        )
        self.previous_rsi = rsi

        if len(values) < 2:
            return SwingSignal(None, close_long, close_short)
        current_hull = hull_moving_average(values, self.period)
        previous_hull = hull_moving_average(values[:-1], self.period)
        current_fast = exponential_moving_average(values, self.fast_length)
        previous_fast = exponential_moving_average(values[:-1], self.fast_length)
        current_slow = exponential_moving_average(values, self.slow_length)
        if None in (current_hull, previous_hull, current_fast, previous_fast, current_slow):
            return SwingSignal(None, close_long, close_short)

        entry = evaluate_entry(
            close=close,
            previous_close=values[-2],
            current_hull=current_hull,  # type: ignore[arg-type]
            previous_hull=previous_hull,  # type: ignore[arg-type]
            current_fast=current_fast,  # type: ignore[arg-type]
            previous_fast=previous_fast,  # type: ignore[arg-type]
            current_slow=current_slow,  # type: ignore[arg-type]
        )
        return SwingSignal(entry, close_long, close_short)


class SwingHullRsiEmaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 440702 bar, signal, sizing, and stop configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    period: PositiveInt = 500
    rsi_length: PositiveInt = 14
    over_sold: PositiveFloat = 70.0
    over_bought: PositiveFloat = 30.0
    fast_length: PositiveInt = 59
    fast_length_l: PositiveInt = 82
    slow_length: PositiveInt = 96
    slow_length_l: PositiveInt = 95
    stop_loss: PositiveInt = 75
    warmup_days: PositiveInt = 33
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class SwingHullRsiEmaStrategy(Strategy):
    """Trade the FMZ HMA regime with EMA entries, RSI exits, and tick stops.

    Changelog 2026-09-26 (Strategy Refactor V3): the source fixed ``order_cash``
    (10000 per entry) is replaced by the shared managed capital-fraction decision with
    the Runtime exposure snapshot (order_fraction 0.1 of initial_capital 10000 x
    leverage 10 keeps the preset notional). The source doubled reversal order is
    replaced by a reduce-only close first; the new side opens from
    ``on_position_closed`` only when the account is flat with no pending orders. The
    source reduce-only tick stop stays the loss exit; after a restart a position with
    no working reduce-only stop gets one rebuilt from the actual average fill
    (``avg_px_open``), or is closed when the price is already through that level or no
    strategy position record exists. RSI exits latch reduce-only closes until flat.
    ``on_stop`` cancels orders and closes reduce-only.
    """

    def __init__(self, config: SwingHullRsiEmaStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._entry_orders: dict[object, tuple[str, object]] = {}
        self._exit_pending = False
        self._deferred_entry = None

    def _new_signal(self) -> SwingHullRsiEmaSignal:
        """Return clean signal state for startup and engine resets."""
        return SwingHullRsiEmaSignal(
            period=self.config.period,
            rsi_length=self.config.rsi_length,
            over_sold=self.config.over_sold,
            over_bought=self.config.over_bought,
            fast_length=self.config.fast_length,
            slow_length=self.config.slow_length,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        signal = self.signal.update(close)
        if not allow_orders or self._entry_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = (
            in_position
            and not self._exit_pending
            and not self._has_protective_stop()
            and not self._restore_stop(is_long=is_long, close=close)
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if (is_long and signal.close_long) or (is_short and signal.close_short):
            self._latch_exit(True)
            return
        if signal.entry_side is not None:
            self._enter(signal.entry_side, close)

    def _enter(self, side: str, close: float) -> None:
        """Open when flat; against an open position close reduce-only first."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: str, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self._entry_orders[order.client_order_id] = (side, quantity)
        self.submit_order(order)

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _has_protective_stop(self) -> bool:
        trade_id = self.config.instrument_id
        orders = list(self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id))
        orders += list(self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id))
        return any(order.is_reduce_only for order in orders)

    def _restore_stop(self, *, is_long: bool, close: float) -> bool:
        """Rebuild a missing reduce-only stop (restart) from the actual average fill.

        Returns False when there is no strategy position record or the price is already
        through the rebuilt level, so the caller closes instead of holding unprotected.
        """
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        position = positions[0]
        entry = float(position.avg_px_open)
        distance = self.instrument.price_increment.as_double() * self.config.stop_loss * 10
        trigger = entry - distance if is_long else entry + distance
        if entry <= 0.0 or trigger <= 0.0 or (close <= trigger if is_long else close >= trigger):
            return False
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=position.quantity,
                trigger_price=self.instrument.make_price(trigger),
                trigger_type=TriggerType.LAST_PRICE,
                reduce_only=True,
            )
        )
        return True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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

    def on_order_filled(self, event: OrderFilled) -> None:
        entry = self._entry_orders.pop(event.client_order_id, None)
        if entry is None or self.instrument is None:
            return
        side, target_quantity = entry
        stop_distance = self.instrument.price_increment.as_double() * self.config.stop_loss * 10
        trigger = event.last_px.as_double() - stop_distance if side == "LONG" else event.last_px.as_double() + stop_distance
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            quantity=target_quantity,
            trigger_price=self.instrument.make_price(trigger),
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=True,
        )
        self.submit_order(stop_order)

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._entry_orders.pop(event.client_order_id, None)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        self._entry_orders.pop(event.client_order_id, None)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal = self._new_signal()
        self._entry_orders.clear()
