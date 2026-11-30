from __future__ import annotations

from datetime import timedelta
from typing import Any

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _signal_for_previous_bar(open_price: float, close_price: float) -> OrderSide | None:
    """Return the source signal, including its counter-candle direction."""
    if close_price < open_price:
        return OrderSide.BUY
    if close_price > open_price:
        return OrderSide.SELL
    return None


def _take_profit_hit(
    side: OrderSide,
    entry_price: float,
    bar_high: float,
    bar_low: float,
    tick_size: float,
    target_ticks: float,
) -> bool:
    """Evaluate a Pine ``strategy.exit(profit=...)`` distance in ticks."""
    if side == OrderSide.BUY:
        return bar_high >= entry_price + target_ticks * tick_size
    return bar_low <= entry_price - target_ticks * tick_size


STRATEGY_SLUG = "fixed-time-breakback"


class FixedTimeBreakbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    desired_hour: int = 8
    desired_minute: int = 35
    long_profit_target_ticks: PositiveFloat = 1000.0
    short_profit_target_ticks: PositiveFloat = 500.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class FixedTimeBreakback(Strategy):
    """Trade against the previous candle and exit at side-specific tick targets.

    The FMZ Pine source computes an 08:35 timestamp only for chart shading. Its
    entries are not gated by that timestamp, so this port intentionally trades
    on every configured bar. The source labels its candle tests in the opposite
    direction to their comparisons: a down candle buys and an up candle sells.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1 SOL maps to ``order_fraction``). Any
    close (opposite signal or tick profit target) is reduce-only, and a following entry is
    deferred to ``on_position_closed`` once flat with nothing pending. The added
    ``stop_loss_pct`` loss exit (not in the source) closes when a completed bar breaches
    the percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FixedTimeBreakbackConfig) -> None:
        super().__init__(config)
        if not 0 <= config.desired_hour <= 23:
            raise ValueError("desired_hour must be between 0 and 23")
        if not 0 <= config.desired_minute <= 59:
            raise ValueError("desired_minute must be between 0 and 59")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data: Any) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._remember_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_open = self._previous_open
        previous_close = self._previous_close
        self._remember_bar(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if previous_open is None or previous_close is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        target_hit = False
        position = self._open_position()
        if position is not None:
            entry_price = float(position.avg_px_open)
            tick_size = self.instrument.price_increment.as_double()
            if is_long:
                target_hit = _take_profit_hit(
                    OrderSide.BUY, entry_price, high, low, tick_size,
                    float(self.config.long_profit_target_ticks),
                )
            elif is_short:
                target_hit = _take_profit_hit(
                    OrderSide.SELL, entry_price, high, low, tick_size,
                    float(self.config.short_profit_target_ticks),
                )
        holding_long = is_long and not target_hit
        holding_short = is_short and not target_hit

        signal = _signal_for_previous_bar(previous_open, previous_close)
        side: OrderSide | None = None
        if signal == OrderSide.BUY and not holding_long:
            side = OrderSide.BUY
        elif signal == OrderSide.SELL and not holding_short:
            side = OrderSide.SELL
        if in_position and (target_hit or side is not None):
            # Close reduce-only first; any new entry opens only once actually flat.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        position = self._open_position()
        if position is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _remember_bar(self, bar: Bar) -> None:
        self._previous_open = bar.open.as_double()
        self._previous_close = bar.close.as_double()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous_open = None
        self._previous_close = None
        self._exit_pending = False
        self._deferred_entry = None
