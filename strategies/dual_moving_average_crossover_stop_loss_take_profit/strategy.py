from __future__ import annotations

from datetime import timedelta
from enum import Enum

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.enums import PositionSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-crossover-stop-loss-take-profit"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)

class SignalDirection(Enum):
    """Represent a crossover direction from a completed source bar."""

    LONG = "long"
    SHORT = "short"


def crossover_direction(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> SignalDirection | None:
    """Return the Pine crossover direction, or None when no crossing occurred."""
    if current_fast > current_slow and previous_fast <= previous_slow:
        return SignalDirection.LONG
    if current_fast < current_slow and previous_fast >= previous_slow:
        return SignalDirection.SHORT
    return None


def protective_prices(
    direction: SignalDirection,
    entry_price: float,
    stop_loss_points: float,
    profit_target_points: float,
) -> tuple[float, float]:
    """Return the stop trigger and take-profit price for an open position."""
    if direction is SignalDirection.LONG:
        return entry_price - stop_loss_points, entry_price + profit_target_points
    return entry_price + stop_loss_points, entry_price - profit_target_points


class DualMovingAverageCrossoverStopLossTakeProfitConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration for the dual-EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 5
    slow_period: PositiveInt = 200
    stop_loss_points: PositiveFloat = 50.0
    profit_target_points: PositiveFloat = 200.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00224


class DualMovingAverageCrossoverStopLossTakeProfit(Strategy):
    """Migrate the completed one-hour bar behavior of FMZ strategy 453235.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source reduce-only stop-market and take-profit orders
    are kept and derived from the actual average entry price. An opposite crossover
    closes reduce-only first; the new entry is sized only after ``on_position_closed``
    proves the account flat, so it never opens while the opposite position is live.

    Restart protection: every live bar, a net position without an open (or in-flight)
    reduce-only stop gets its stop and target re-submitted from the cached position's
    ``avg_px_open``; without a single strategy position record, or when that stop is
    already crossed, the position is closed through a reduce-only exit latch that
    blocks entries until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and flat-checked reversal.
    2026-09-26: restart stop re-creation and exit latch.
    """

    def __init__(self, config: DualMovingAverageCrossoverStopLossTakeProfitConfig) -> None:
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be at least 0.01")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.previous_fast_ema: float | None = None
        self.previous_slow_ema: float | None = None
        self.pending_reversal: SignalDirection | None = None
        self._reference_price: float | None = None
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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_fast = self.previous_fast_ema
        previous_slow = self.previous_slow_ema
        self._reference_price = bar.close.as_double()
        self._update_indicators(self._reference_price)
        if self._restart_guard(self._reference_price):
            return
        if not self._indicators_initialized() or previous_fast is None or previous_slow is None:
            return

        direction = crossover_direction(
            previous_fast,
            previous_slow,
            self.fast_ema.value,
            self.slow_ema.value,
        )
        if direction is None or self.pending_reversal is not None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction is SignalDirection.LONG and is_long) or (
            direction is SignalDirection.SHORT and is_short
        ):
            return

        if is_long or is_short:
            # Pine reverses an existing position on the opposite crossover.
            self.pending_reversal = direction
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        self.cancel_all_orders(self.config.instrument_id)
        self._submit_entry(direction, self._reference_price)

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        direction = SignalDirection.LONG if event.side == PositionSide.LONG else SignalDirection.SHORT
        self._submit_protection(direction, event.quantity, event.avg_px_open)

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if self.pending_reversal is not None:
            direction = self.pending_reversal
            self.pending_reversal = None
            if not self._is_flat():
                return
            self._submit_entry(direction, self._reference_price)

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
        if any(o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        direction = SignalDirection.LONG if is_long else SignalDirection.SHORT
        stop, _ = protective_prices(
            direction, entry, self.config.stop_loss_points, self.config.profit_target_points,
        )
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        self._submit_protection(direction, positions[0].quantity, entry)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.pending_reversal = None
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

    def _update_indicators(self, close: float) -> None:
        """Preserve the latest EMA pair before updating it with the new close."""
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.previous_fast_ema = self.fast_ema.value
        self.previous_slow_ema = self.slow_ema.value

    def _indicators_initialized(self) -> bool:
        return self.fast_ema.initialized and self.slow_ema.initialized

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _submit_entry(self, direction: SignalDirection, price: float | None) -> None:
        """Submit one managed market entry while preserving Pine's no-pyramiding behavior."""
        if price is None or self.instrument is None:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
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

    def _submit_protection(
        self,
        direction: SignalDirection,
        quantity: Quantity,
        entry_price: float,
    ) -> None:
        """Submit reduce-only stop and target orders from the actual average entry price."""
        assert self.instrument is not None
        stop_price, target_price = protective_prices(
            direction,
            entry_price,
            self.config.stop_loss_points,
            self.config.profit_target_points,
        )
        exit_side = OrderSide.SELL if direction is SignalDirection.LONG else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
            tags=["STOP_LOSS"],
        )
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(target_price),
            reduce_only=True,
            tags=["TAKE_PROFIT"],
        )
        self.submit_order(stop_order)
        self.submit_order(target_order)

    def on_stop(self) -> None:
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.previous_fast_ema = None
        self.previous_slow_ema = None
        self.pending_reversal = None
        self._reference_price = None
        self._exit_pending = False
