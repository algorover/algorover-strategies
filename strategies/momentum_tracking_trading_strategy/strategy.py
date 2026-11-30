from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-tracking-trading-strategy"


def signal_side(open_price: float, close_price: float, direction: str) -> OrderSide | None:
    """Return the source candle-direction signal, or None for a flat candle."""
    if close_price == open_price:
        return None
    forward_side = OrderSide.BUY if close_price > open_price else OrderSide.SELL
    if direction == "Forward":
        return forward_side
    if direction == "Inverse":
        return OrderSide.SELL if forward_side == OrderSide.BUY else OrderSide.BUY
    raise ValueError("direction must be Forward or Inverse")


def exit_distances(
    price_increment: float,
    take_profit_pips: int,
    stop_loss_pips: int,
    ticks_per_ten_pips: int,
) -> tuple[float, float]:
    """Convert the Pine profit/loss tick counts into absolute price distances."""
    if ticks_per_ten_pips == 100:
        tick_multiplier = 10
    elif ticks_per_ten_pips == 1000:
        tick_multiplier = 100
    else:
        raise ValueError("ticks_per_ten_pips must be 100 or 1000")
    return (
        take_profit_pips * tick_multiplier * price_increment,
        stop_loss_pips * tick_multiplier * price_increment,
    )


class MomentumTrackingTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    direction: str = "Forward"
    anchor_hour: int = 11
    take_profit_pips: int = 10
    stop_loss_pips: int = 10
    ticks_per_ten_pips: int = 100
    warmup_days: int = 0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000734


class MomentumTrackingTradingStrategy(Strategy):
    """Trade every 30-minute candle color with fixed tick-based exits.

    FMZ 435987 hard-codes both date and trade-time gates to true, so the source
    trades every completed bar despite exposing start-date and anchor-hour inputs.
    Pine's default no-pyramiding lifecycle is retained: same-side signals do
    nothing, while opposite signals close and reverse the position.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. Opposite signals
    close reduce-only first and open only after ``on_position_closed`` proves
    the account flat with nothing pending. Tick exits cancel open orders and
    latch reduce-only closes until flat; a position without a recorded entry
    reference (for example after a restart) rebuilds it from the actual average
    entry price, or is closed when none is available.
    """

    def __init__(self, config: MomentumTrackingTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.direction not in {"Forward", "Inverse"}:
            raise ValueError("direction must be Forward or Inverse")
        if not 0 <= config.anchor_hour <= 23:
            raise ValueError("anchor_hour must be between 0 and 23")
        if config.take_profit_pips < 5 or config.stop_loss_pips < 5:
            raise ValueError("take_profit_pips and stop_loss_pips must be at least 5")
        if config.ticks_per_ten_pips not in {100, 1000}:
            raise ValueError("ticks_per_ten_pips must be 100 or 1000")
        if config.warmup_days < 0:
            raise ValueError("warmup_days must be non-negative")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._entry_price: float | None = None
        self._entry_side: OrderSide | None = None
        self._pending_entry_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._capture_entry(bar, is_long=is_long, is_short=is_short)
        in_position = is_long or is_short

        exit_now = False
        if in_position and not self._exit_pending:
            exit_now = not self._ensure_entry_reference(is_long=is_long)
            exit_now = exit_now or self._exit_reached(bar, is_long=is_long, is_short=is_short)
        if exit_now or self._exit_pending:
            self._clear_entry()
            if self._latch_exit(in_position) or exit_now:
                return
            is_long = False
            is_short = False

        side = signal_side(
            bar.open.as_double(),
            bar.close.as_double(),
            self.config.direction,
        )
        if side is None or self._has_pending():
            return
        if side == OrderSide.BUY:
            if is_long:
                return
        elif is_short:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, bar.close.as_double())

    def _ensure_entry_reference(self, *, is_long: bool) -> bool:
        """Rebuild a missing tick-exit reference from the actual average entry."""
        position_side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._entry_price is not None and self._entry_side == position_side:
            return True
        if self._pending_entry_side == position_side:
            # The entry fill is captured from the next bar open.
            return True
        average_entry = self._average_entry()
        if average_entry is None:
            return False
        self._entry_price = average_entry
        self._entry_side = position_side
        self._pending_entry_side = None
        return True

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry(side, price)

    def _capture_entry(self, bar: Bar, *, is_long: bool, is_short: bool) -> None:
        # Market entries submitted at a bar close fill at the next bar open.
        if self._pending_entry_side == OrderSide.BUY and is_long:
            self._entry_price = bar.open.as_double()
            self._entry_side = OrderSide.BUY
            self._pending_entry_side = None
        elif self._pending_entry_side == OrderSide.SELL and is_short:
            self._entry_price = bar.open.as_double()
            self._entry_side = OrderSide.SELL
            self._pending_entry_side = None
        elif not is_long and not is_short and self._pending_entry_side is None:
            self._clear_entry()

    def _exit_reached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._entry_price is None or self._entry_side is None:
            return False
        take_distance, stop_distance = exit_distances(
            self.instrument.price_increment.as_double(),
            self.config.take_profit_pips,
            self.config.stop_loss_pips,
            self.config.ticks_per_ten_pips,
        )
        if is_long and self._entry_side == OrderSide.BUY:
            take_price = self._entry_price + take_distance
            stop_price = self._entry_price - stop_distance
            return bar.high.as_double() >= take_price or bar.low.as_double() <= stop_price
        if is_short and self._entry_side == OrderSide.SELL:
            take_price = self._entry_price - take_distance
            stop_price = self._entry_price + stop_distance
            return bar.low.as_double() <= take_price or bar.high.as_double() >= stop_price
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._pending_entry_side = side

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _clear_entry(self) -> None:
        self._entry_price = None
        self._entry_side = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._clear_entry()
        self._pending_entry_side = None
        self._exit_pending = False
        self._deferred_entry = None
