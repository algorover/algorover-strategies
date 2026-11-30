from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-dual-moving-average-crossover-trend-following-strategy"

Action = Literal["ENTER_LONG", "CLOSE_LONG"]


def crossover_action(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
    has_long: bool,
) -> Action | None:
    """Return the Pine crossover action for the current completed bar."""
    crossed_above = previous_fast <= previous_slow and current_fast > current_slow
    crossed_below = previous_fast >= previous_slow and current_fast < current_slow
    if crossed_above and not has_long:
        return "ENTER_LONG"
    if crossed_below and has_long:
        return "CLOSE_LONG"
    return None


class EmaDualMovingAverageCrossoverTrendFollowingStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    """Configuration preserving the numeric defaults from FMZ strategy 446561."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 9
    slow_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.005889
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0071


class EmaDualMovingAverageCrossoverTrendFollowingStrategy(Strategy):
    """Run the source long-only EMA crossover strategy on completed bar closes.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (current equity, gross position, reserved opening orders).
    A ``stop_loss_pct`` stop from the actual average entry price (``avg_px_open``) is checked
    on completed bars; because it is derived from the live position it also protects a
    position found after a restart. A stop hit, or a net position without a strategy position
    record, cancels open orders and latches reduce-only closing until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (replaces fixed quantity 1),
    percent stop from the actual fill and exit latch.
    """

    def __init__(
        self,
        config: EmaDualMovingAverageCrossoverTrendFollowingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct <= 99.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 99")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self._update_indicators(bar)
        in_position = self.portfolio.is_net_long(self.config.instrument_id) or (
            self.portfolio.is_net_short(self.config.instrument_id)
        )
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
        if (
            not self.slow_ema.initialized
            or previous_fast is None
            or previous_slow is None
            or self._has_pending_orders()
        ):
            return

        position = self._open_position()
        action = crossover_action(
            previous_fast,
            previous_slow,
            self.fast_ema.value,
            self.slow_ema.value,
            position is not None and position.is_long,
        )
        if action == "ENTER_LONG":
            self._enter_long(bar.close.as_double())
        elif action == "CLOSE_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _stop_hit(self, low: float) -> bool:
        """Long stop from the actual average entry; no strategy record means exit."""
        position = self._open_position()
        if position is None or not position.is_long:
            # Net position without a long strategy record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_indicators(self, bar: Bar) -> None:
        """Store prior EMA values, then update both EMAs from the bar close."""
        if self.slow_ema.has_inputs:
            self.previous_fast = self.fast_ema.value
            self.previous_slow = self.slow_ema.value
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        """Return whether an order could make another transition unsafe."""
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        """Submit the single long market entry used by the source strategy."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.previous_fast = None
        self.previous_slow = None
        self._exit_pending = False
