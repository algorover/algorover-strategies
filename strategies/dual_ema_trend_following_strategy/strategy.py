from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-trend-following-strategy"


def backstop_stop_hit(
    *, is_long: bool, avg_entry_price: float | None, high: float, low: float, stop_loss_pct: float,
) -> bool:
    """Mandatory percent stop from the actual average fill; unknown entry fails closed.

    Compared scaled by 100 so an exact boundary touch is not missed by float rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


def crossover_action(
    *,
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
    sides: str,
) -> str | None:
    """Return the source-equivalent action for one completed-bar EMA crossover."""
    crossed_up = current_fast > current_slow and previous_fast <= previous_slow
    crossed_down = current_fast < current_slow and previous_fast >= previous_slow
    if crossed_up:
        if sides in {"Long", "Both"}:
            return "ENTER_LONG"
        if sides == "Short":
            return "EXIT_SHORT"
    if crossed_down:
        if sides in {"Short", "Both"}:
            return "ENTER_SHORT"
        if sides == "Long":
            return "EXIT_LONG"
    return None


def protective_exit_reason(
    *,
    is_long: bool,
    entry_price: float,
    high: float,
    low: float,
    stop_input: float,
    take_profit_input: float,
    percent_or_pips: str,
    tick_size: float,
    point_value: float,
) -> str | None:
    """Evaluate bar-based protective exits, returning ``STOP`` before ``TARGET``.

    Inputs in percent mode become price distances from the entry. Pips mode uses
    the source's tick-based ``strategy.exit`` units. A stop wins when both levels
    occur in the same OHLC bar because intrabar ordering is unavailable.
    """
    if entry_price <= 0.0 or tick_size <= 0.0 or point_value <= 0.0:
        return None

    if percent_or_pips == "Percent":
        stop_distance = entry_price * stop_input / 100.0 * point_value
        target_distance = entry_price * take_profit_input / 100.0 * point_value
    else:
        stop_distance = stop_input * tick_size
        target_distance = take_profit_input * tick_size

    if stop_input > 0.0:
        stop_price = entry_price - stop_distance if is_long else entry_price + stop_distance
        if (is_long and low <= stop_price) or (not is_long and high >= stop_price):
            return "STOP"
    if take_profit_input > 0.0:
        target_price = entry_price + target_distance if is_long else entry_price - target_distance
        if (is_long and high >= target_price) or (not is_long and low <= target_price):
            return "TARGET"
    return None


class DualEmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual EMA crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 8
    slow_ema_period: PositiveInt = 21
    sides: str = "Both"
    percent_or_pips: str = "Percent"
    stop_loss_long: float = 0.0
    stop_loss_short: float = 0.0
    take_profit_long: float = 0.0
    take_profit_short: float = 0.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualEmaTrendFollowing(Strategy):
    """Reverse or exit positions when completed-bar fast and slow EMAs cross.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes the opposite side reduce-only first and opens the new side
    only once the strategy is flat with no working orders. The source's
    optional stop/target inputs are kept; a mandatory ``stop_loss_pct`` stop
    from the actual average fill, checked on completed bars, latches
    reduce-only closes until flat with no working orders.
    """

    def __init__(self, config: DualEmaTrendFollowingConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self._entry_reference = 0.0
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if self.config.fast_ema_period >= self.config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if self.config.sides not in {"Long", "Short", "Both", "None"}:
            raise ValueError("sides must be Long, Short, Both, or None")
        if self.config.percent_or_pips not in {"Percent", "Pips"}:
            raise ValueError("percent_or_pips must be Percent or Pips")
        protective_inputs = (
            self.config.stop_loss_long,
            self.config.stop_loss_short,
            self.config.take_profit_long,
            self.config.take_profit_short,
        )
        if any(value < 0.0 for value in protective_inputs):
            raise ValueError("protective exit inputs must be non-negative")
        if self.config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if self.config.order_fraction > 1.0 or self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        required = self.config.bar_type.spec.timedelta * self.config.slow_ema_period
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days provides {available}, but at least {required} is required")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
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

        indicators_ready = self.fast_ema.initialized and self.slow_ema.initialized
        previous_fast = self.fast_ema.value
        previous_slow = self.slow_ema.value
        self._update_indicators(bar)
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or ((is_long or is_short) and self._backstop_hit(bar, is_long)):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
            return
        if not indicators_ready or self._has_pending_orders():
            return

        if self.portfolio.is_net_long(self.config.instrument_id):
            if self._protective_exit_hit(bar, is_long=True):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        elif self.portfolio.is_net_short(self.config.instrument_id):
            if self._protective_exit_hit(bar, is_long=False):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        else:
            self._entry_reference = 0.0

        action = crossover_action(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            current_fast=self.fast_ema.value,
            current_slow=self.slow_ema.value,
            sides=self.config.sides,
        )
        close = bar.close.as_double()
        if action == "ENTER_LONG":
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._reverse(OrderSide.BUY, close)
            elif not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif action == "ENTER_SHORT":
            if self.portfolio.is_net_long(self.config.instrument_id):
                self._reverse(OrderSide.SELL, close)
            elif not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
        elif action == "EXIT_LONG" and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "EXIT_SHORT" and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _backstop_hit(self, bar: Bar, is_long: bool) -> bool:
        return backstop_stop_hit(
            is_long=is_long,
            avg_entry_price=self._average_entry_price(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; open only after flat with no orders."""
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending_orders():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _protective_exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        assert self.instrument is not None
        entry = self._average_entry_price() or self._entry_reference
        stop_input = self.config.stop_loss_long if is_long else self.config.stop_loss_short
        target_input = (
            self.config.take_profit_long if is_long else self.config.take_profit_short
        )
        reason = protective_exit_reason(
            is_long=is_long,
            entry_price=entry,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_input=stop_input,
            take_profit_input=target_input,
            percent_or_pips=self.config.percent_or_pips,
            tick_size=self.instrument.price_increment.as_double(),
            point_value=float(self.instrument.multiplier),
        )
        return reason is not None

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_reference = price
        self.submit_order(order)

    def _position_quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._entry_reference = 0.0
        self._exit_pending = False
        self._pending_entry = None
