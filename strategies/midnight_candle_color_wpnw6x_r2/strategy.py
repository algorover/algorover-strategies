from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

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


STRATEGY_SLUG = "midnight-candle-color-wpnw6x-r2"

class MidnightCandleSignal:
    """Preserve the source clock expression and its previous-bar color lookup."""

    def __init__(self, source_hour_shift: int = 5) -> None:
        if not 0 <= source_hour_shift <= 23:
            raise ValueError("source_hour_shift must be between 0 and 23")
        self.source_hour_shift = source_hour_shift
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._midnight_color: str | None = None
        self._last_time: datetime | None = None

    def update(self, bar_time: datetime, bar_open: float, close: float) -> str | None:
        """Consume one completed bar and return LONG, SHORT, or no signal."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if bar_open <= 0 or close <= 0:
            raise ValueError("bar prices must be positive")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")

        shifted_hour = (utc_time.hour - self.source_hour_shift) % 24
        if shifted_hour == 0 and utc_time.minute == 0:
            if self._previous_open is not None and self._previous_close is not None:
                self._midnight_color = (
                    "GREEN" if self._previous_close > self._previous_open else "RED"
                )

        direction: str | None = None
        if shifted_hour == 1 and utc_time.minute == 0:
            if self._midnight_color == "GREEN":
                direction = "LONG"
            elif self._midnight_color == "RED":
                direction = "SHORT"

        self._previous_open = bar_open
        self._previous_close = close
        self._last_time = utc_time
        return direction

    def reset(self) -> None:
        """Clear all retained candle and clock state."""
        self._previous_open = None
        self._previous_close = None
        self._midnight_color = None
        self._last_time = None


def bracket_exit_reason(
    side: str,
    bar_open: float,
    high: float,
    low: float,
    reference_close: float,
    stop_distance: float,
    take_profit_distance: float,
) -> str | None:
    """Return the first bracket level touched under Pine's intrabar path model."""
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT")
    if stop_distance <= 0 or take_profit_distance <= 0:
        raise ValueError("exit distances must be positive")
    if high < low or not low <= bar_open <= high:
        raise ValueError("bar prices must satisfy low <= open <= high")

    stop = reference_close - stop_distance if side == "LONG" else reference_close + stop_distance
    take_profit = (
        reference_close + take_profit_distance
        if side == "LONG"
        else reference_close - take_profit_distance
    )
    stop_touched = low <= stop if side == "LONG" else high >= stop
    take_profit_touched = high >= take_profit if side == "LONG" else low <= take_profit
    if stop_touched and take_profit_touched:
        high_first = abs(bar_open - high) < abs(bar_open - low)
        if side == "LONG":
            return "TAKE_PROFIT" if high_first else "STOP_LOSS"
        return "STOP_LOSS" if high_first else "TAKE_PROFIT"
    if stop_touched:
        return "STOP_LOSS"
    if take_profit_touched:
        return "TAKE_PROFIT"
    return None


class MidnightCandleColorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 437811 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    source_hour_shift: int = 5
    stop_loss_ticks: PositiveInt = 200
    long_take_profit_ticks: PositiveInt = 57
    short_take_profit_ticks: PositiveInt = 50
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00009


class MidnightCandleColorStrategy(Strategy):
    """Trade the delayed candle-color signal with fixed close-based brackets.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; ``order_fraction`` replaces the source fixed quantity of one
    unit (1 SOL at the benchmark-window median close). An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed`` proves
    the account flat with no pending orders, instead of one double-size netting order. A
    bracket exit (or a position with no computable bracket) cancels open orders and latches
    reduce-only closes until actually flat with nothing pending. A position without a
    recorded bracket reference (for example after a restart) uses the actual average entry
    price as the reference close.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket rebuild from the average entry and exit latch.
    """

    def __init__(self, config: MidnightCandleColorConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal = MidnightCandleSignal(source_hour_shift=config.source_hour_shift)
        self._exit_reference_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        assert self.instrument is not None
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        bar_open = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        position_side = self._position_side()
        if allow_orders:
            # A deferred reversal entry belongs to the bar that produced it only.
            self._deferred_entry = None

        exit_now = False
        if allow_orders and position_side is not None:
            if self._exit_reference_close is None:
                # No recorded bracket (e.g. restart): anchor it on the actual average entry.
                self._exit_reference_close = self._average_entry()
            if self._exit_reference_close is None:
                exit_now = True
            else:
                tick_size = self.instrument.price_increment.as_double()
                take_profit_ticks = (
                    int(self.config.long_take_profit_ticks)
                    if position_side == "LONG"
                    else int(self.config.short_take_profit_ticks)
                )
                exit_reason = bracket_exit_reason(
                    position_side,
                    bar_open,
                    high,
                    low,
                    self._exit_reference_close,
                    tick_size * int(self.config.stop_loss_ticks),
                    tick_size * take_profit_ticks,
                )
                exit_now = exit_reason is not None

        direction = self.signal.update(bar_time, bar_open, close)
        if allow_orders and (exit_now or self._exit_pending):
            self._exit_reference_close = None
            if self._latch_exit(position_side is not None) or exit_now:
                return
            position_side = None

        if not allow_orders or direction is None:
            return

        # Pine refreshes the matching exit bracket even when pyramiding blocks re-entry.
        self._exit_reference_close = close
        if direction == position_side or self._has_pending_orders():
            return
        if position_side is not None:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(direction, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position_side() is not None or self._has_pending_orders():
            return
        self._submit_entry(direction, price)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: str, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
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
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_reference_close = None
        self._exit_pending = False
        self._deferred_entry = None
