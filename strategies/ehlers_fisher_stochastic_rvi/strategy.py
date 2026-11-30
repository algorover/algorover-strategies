from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import log
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ehlers-fisher-stochastic-rvi"

SignalAction = Literal["long", "short"]


def fisher_stochastic(value: float, window: tuple[float, ...], smoothed: tuple[float, ...]) -> float:
    """Return Pine v3 FisherStoch for one value and its completed history."""
    if not window:
        raise ValueError("Stochastic window must not be empty")
    lowest = min(window)
    highest = max(window)
    stochastic = 0.0 if highest == lowest else (value - lowest) / (highest - lowest)
    if stochastic != smoothed[-1]:
        raise ValueError("Current stochastic value must end the smoothing window")
    weighted = (4.0 * smoothed[-1] + 3.0 * smoothed[-2] + 2.0 * smoothed[-3] + smoothed[-4]) / 10.0
    numerator = 1.0 + 1.98 * (weighted - 0.5)
    denominator = 1.0 - 1.98 * (weighted - 0.5)
    return 0.5 * log(numerator / denominator) / 2.64


def crossover_action(
    previous_previous: float,
    previous: float,
    current: float,
    opposite_trade: bool,
) -> SignalAction | None:
    """Map a strict signal/trigger crossover to the source trade direction."""
    threshold = 2.0 / 2.64
    if abs(current) <= threshold:
        return None
    crossed_over = current > previous and previous <= previous_previous
    crossed_under = current < previous and previous >= previous_previous
    if crossed_under:
        return "long" if opposite_trade else "short"
    if crossed_over:
        return "short" if opposite_trade else "long"
    return None


def should_close_losing_position(open_profit: float, bars_since_entry: int) -> bool:
    """Return whether the source timed losing-position exit is active."""
    return open_profit < 0.0 and bars_since_entry > 8


def update_signed_fill(
    signed_quantity: float,
    entry_price: float,
    fill_delta: float,
    fill_price: float,
) -> tuple[float, float]:
    """Return signed position quantity and average entry after one fill."""
    if fill_delta == 0.0:
        return signed_quantity, entry_price
    updated = signed_quantity + fill_delta
    if signed_quantity == 0.0 or signed_quantity * fill_delta > 0.0:
        total = abs(signed_quantity) + abs(fill_delta)
        average = (entry_price * abs(signed_quantity) + fill_price * abs(fill_delta)) / total
        return updated, average
    if updated == 0.0:
        return 0.0, 0.0
    if signed_quantity * updated < 0.0:
        return updated, fill_price
    return updated, entry_price


@dataclass
class EhlersFisherState:
    """Incremental completed-bar state for the source Pine calculations."""

    length: int

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError("Length must be positive")
        self.bodies: deque[float] = deque(maxlen=4)
        self.ranges: deque[float] = deque(maxlen=4)
        self.weighted_bodies: deque[float] = deque(maxlen=self.length)
        self.weighted_ranges: deque[float] = deque(maxlen=self.length)
        self.rvi_values: deque[float] = deque(maxlen=self.length)
        self.stochastic_values: deque[float] = deque(maxlen=4)
        self.signals: deque[float] = deque(maxlen=3)

    def update(self, open_price: float, high: float, low: float, close: float) -> float | None:
        """Consume one completed bar and return a signal when fully initialized."""
        self.bodies.append(close - open_price)
        self.ranges.append(high - low)
        if len(self.bodies) < 4:
            return None

        body = (self.bodies[-1] + 2.0 * self.bodies[-2] + 2.0 * self.bodies[-3] + self.bodies[-4]) / 6.0
        bar_range = (self.ranges[-1] + 2.0 * self.ranges[-2] + 2.0 * self.ranges[-3] + self.ranges[-4]) / 6.0
        self.weighted_bodies.append(body)
        self.weighted_ranges.append(bar_range)
        if len(self.weighted_bodies) < self.length:
            return None

        denominator = sum(self.weighted_ranges)
        rvi = sum(self.weighted_bodies) / denominator if denominator != 0.0 else 0.0
        self.rvi_values.append(rvi)
        if len(self.rvi_values) < self.length:
            return None

        lowest = min(self.rvi_values)
        highest = max(self.rvi_values)
        stochastic = 0.0 if highest == lowest else (rvi - lowest) / (highest - lowest)
        self.stochastic_values.append(stochastic)
        if len(self.stochastic_values) < 4:
            return None

        signal = fisher_stochastic(rvi, tuple(self.rvi_values), tuple(self.stochastic_values))
        self.signals.append(signal)
        return signal

    def action(self, opposite_trade: bool) -> SignalAction | None:
        """Return the current source action once crossover history is available."""
        if len(self.signals) < 3:
            return None
        return crossover_action(self.signals[-3], self.signals[-2], self.signals[-1], opposite_trade)

    def reset(self) -> None:
        """Clear all rolling values."""
        self.bodies.clear()
        self.ranges.clear()
        self.weighted_bodies.clear()
        self.weighted_ranges.clear()
        self.rvi_values.clear()
        self.stochastic_values.clear()
        self.signals.clear()


class EhlersFisherStochasticRviConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the Ehlers Fisher Stochastic RVI strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 10
    opposite_trade: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EhlersFisherStochasticRvi(Strategy):
    """Preserve the completed-bar signals of FMZ strategy 436218.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite crossover closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; a same-direction signal does not resize the position. The
    source timed losing-position exit is kept, and the added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price. Both exits latch until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (replacing percent-of-equity
    target orders), close-then-open reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersFisherStochasticRviConfig) -> None:
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.indicator = EhlersFisherState(config.length)
        self.signed_quantity = 0.0
        self.entry_price = 0.0
        self.bars_since_entry = 0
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
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        self._update_indicator(bar)
        self.bars_since_entry = self.bars_since_entry + 1 if self.signed_quantity != 0.0 else 0
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self.bars_since_entry = 0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        action = self.indicator.action(self.config.opposite_trade)
        if action is not None and not self._has_pending_orders():
            self._enter_or_reverse(action, close, is_long=is_long, is_short=is_short)
            self.bars_since_entry = 0
            return

        open_profit = (close - self.entry_price) * self.signed_quantity
        if self.signed_quantity != 0.0 and should_close_losing_position(
            open_profit,
            self.bars_since_entry,
        ):
            self._latch_exit(in_position)
            self.bars_since_entry = 0

    def _enter_or_reverse(
        self, action: SignalAction, close: float, *, is_long: bool, is_short: bool,
    ) -> None:
        """Open when flat; reverse by closing first and opening once flat; never resize."""
        side = OrderSide.BUY if action == "long" else OrderSide.SELL
        aligned = is_long if action == "long" else is_short
        opposite = is_short if action == "long" else is_long
        if aligned:
            return
        if opposite:
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _update_indicator(self, bar: Bar) -> None:
        self.indicator.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_order_filled(self, event) -> None:
        """Track fills for the timed losing-position exit."""
        fill_delta = event.last_qty.as_double()
        if event.order_side == OrderSide.SELL:
            fill_delta = -fill_delta
        self.signed_quantity, self.entry_price = update_signed_fill(
            self.signed_quantity,
            self.entry_price,
            fill_delta,
            event.last_px.as_double(),
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.signed_quantity = 0.0
        self.entry_price = 0.0
        self.bars_since_entry = 0
        self._exit_pending = False
        self._deferred_entry = None
