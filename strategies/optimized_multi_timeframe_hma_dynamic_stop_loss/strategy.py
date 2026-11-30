from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from decimal import Decimal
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
from nautilus_trader.model.enums import TrailingOffsetType
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return Pine-compatible WMA, or None before the window is complete."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


def hull_moving_average(values: list[float], length: int) -> float | None:
    """Return the source HMA built from two inner WMAs and one outer WMA."""
    if length < 1:
        raise ValueError("HMA length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, math.floor(math.sqrt(length) + 0.5))
    if len(values) < length + root_length - 1:
        return None
    synthetic: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        prefix = values[:end]
        half = weighted_moving_average(prefix, half_length)
        full = weighted_moving_average(prefix, length)
        assert half is not None and full is not None
        synthetic.append(2.0 * half - full)
    return weighted_moving_average(synthetic, root_length)


class HullCrossSignal:
    """Convert completed closes into the source's HMA-versus-two-bars-ago cross."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        self.length = length
        capacity = length + math.floor(math.sqrt(length) + 0.5) + 4
        self.closes: deque[float] = deque(maxlen=capacity)
        self.hull_values: deque[float | None] = deque(maxlen=4)

    def update(self, close: float) -> str | None:
        """Return LONG or SHORT only on a completed cross, otherwise return None."""
        self.closes.append(close)
        current = hull_moving_average(list(self.closes), self.length)
        self.hull_values.append(current)
        if len(self.hull_values) < 4 or any(value is None for value in self.hull_values):
            return None
        previous_older = self.hull_values[0]
        previous = self.hull_values[2]
        current_older = self.hull_values[1]
        assert previous_older is not None and previous is not None
        assert current_older is not None and current is not None
        was_above = previous > previous_older
        is_above = current > current_older
        if is_above and not was_above:
            return "LONG"
        if not is_above and was_above:
            return "SHORT"
        return None


def is_in_session(timestamp: datetime) -> bool:
    """Return whether a UTC bar open belongs to the source's 18:00-17:00 session."""
    minute = timestamp.hour * 60 + timestamp.minute
    return minute >= 18 * 60 or minute < 17 * 60


def trailing_activation_price(
    entry_price: float,
    tick_size: float,
    activation_ticks: int,
    side: str,
) -> float:
    """Return the absolute activation price for Pine's tick-distance setting."""
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    direction = 1.0 if side == "LONG" else -1.0
    return entry_price + direction * activation_ticks * tick_size


STRATEGY_SLUG = "optimized-multi-timeframe-hma-dynamic-stop-loss"


class OptimizedMultiTimeframeHmaDynamicStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 458242 execution configuration using the source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    length: PositiveInt = 55
    profit_activation_ticks: PositiveInt = 1
    trailing_offset_ticks: PositiveInt = 1
    strategy_direction: str = "long"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 70
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class OptimizedMultiTimeframeHmaDynamicStopLoss(Strategy):
    """Trade FMZ 458242 HMA crosses with its delayed tick-based trailing exit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The legacy fixed 1 BTC order maps to ``order_fraction``
    0.0639 at venue leverage 10 (1 x median daily BTCUSDT close 63,939.3 over the
    benchmark window / (100,000 x 10)). The source doubled the order to reverse in one
    netting order; the port now closes reduce-only first and opens the new side only
    after ``on_position_closed`` proves the account flat with nothing pending. The
    native trailing stop is reduce-only and sized from the filled entry order. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, which also protects
    a restored position that has no trailing order. Stop, session-end and disallowed-
    direction exits latch (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    reduce-only trailing exit from the entry fill, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: OptimizedMultiTimeframeHmaDynamicStopLossConfig) -> None:
        super().__init__(config)
        if config.strategy_direction not in {"long", "short", "all"}:
            raise ValueError("strategy_direction must be long, short, or all")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = HullCrossSignal(config.length)
        self.session_active: bool | None = None
        self.entry_sides: dict[ClientOrderId, tuple[str, object]] = {}
        self.trailing_order_id: ClientOrderId | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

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
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=self.clock.utc_now().tzinfo)
        in_session = is_in_session(timestamp)
        ended = self.session_active is True and not in_session
        self.session_active = in_session
        close = bar.close.as_double()
        side = self.signal.update(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit or ended:
            in_progress = self._latch_exit(in_position)
            if in_progress or ended:
                return
            is_long = is_short = False
        if in_session and side is not None and not self._has_non_protective_orders():
            self._apply_signal(side, close, is_long=is_long, is_short=is_short)

    def _apply_signal(self, side: str, price: float, *, is_long: bool, is_short: bool) -> None:
        """Apply Pine allow_entry_in behavior, including opposite-signal flattening."""
        direction_allowed = self.config.strategy_direction in {side.lower(), "all"}
        if not direction_allowed:
            if (side == "LONG" and is_short) or (side == "SHORT" and is_long):
                self._latch_exit(True)
            return
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        reversing = (side == "LONG" and is_short) or (side == "SHORT" and is_long)
        self._cancel_trailing_order()
        if reversing:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

    def _submit_entry(self, side: str, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.entry_sides[order.client_order_id] = (side, quantity)
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        entry = self.entry_sides.pop(event.client_order_id, None)
        if entry is not None:
            side, quantity = entry
            self._submit_trailing_exit(side, event.last_px.as_double(), quantity)
        elif event.client_order_id == self.trailing_order_id:
            self.trailing_order_id = None

    def _submit_trailing_exit(self, side: str, entry_price: float, quantity) -> None:
        """Attach a reduce-only native trailing stop sized from the filled entry order."""
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        activation_price = self.instrument.make_price(
            trailing_activation_price(
                entry_price,
                tick_size,
                self.config.profit_activation_ticks,
                side,
            ),
        )
        order = self.order_factory.trailing_stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            quantity=quantity,
            trailing_offset=Decimal(self.config.trailing_offset_ticks),
            activation_price=activation_price,
            trailing_offset_type=TrailingOffsetType.TICKS,
            reduce_only=True,
        )
        self.trailing_order_id = order.client_order_id
        self.submit_order(order)

    def _cancel_trailing_order(self) -> None:
        if self.trailing_order_id is None:
            return
        order = self.cache.order(self.trailing_order_id)
        if order is not None and order.is_open:
            self.cancel_order(order)
        self.trailing_order_id = None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.trailing_order_id = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_non_protective_orders(self) -> bool:
        orders = self.cache.orders_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ) + self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(order.client_order_id != self.trailing_order_id for order in orders)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signal = HullCrossSignal(self.config.length)
        self.session_active = None
        self.entry_sides.clear()
        self.trailing_order_id = None
