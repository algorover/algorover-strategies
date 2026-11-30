from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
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


STRATEGY_SLUG = "dynamic-ratio-ochl-crossover"


class SignalDirection(Enum):
    """Represent a crossover direction from a completed source bar."""

    LONG = "long"
    SHORT = "short"


class ExitReason(Enum):
    """Represent the first source exit touched within a completed bar."""

    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"


@dataclass
class HigherTimeframeRange:
    """Track the current and previous completed range for one duration."""

    duration_minutes: int
    bucket: tuple[int, int] | None = None
    current_high: float | None = None
    current_low: float | None = None
    previous_high: float | None = None
    previous_low: float | None = None

    def update(self, ts_event: int, high: float, low: float) -> tuple[float, float] | None:
        """Return the previous completed high-low pair available to this bar."""
        completed_minute = (ts_event - 1) // (60 * 1_000_000_000)
        day = completed_minute // 1440
        minute_of_day = completed_minute % 1440
        bucket = (day, minute_of_day // self.duration_minutes)
        if self.bucket is None:
            self.bucket = bucket
            self.current_high = high
            self.current_low = low
            return None
        if bucket != self.bucket:
            self.previous_high = self.current_high
            self.previous_low = self.current_low
            self.bucket = bucket
            self.current_high = high
            self.current_low = low
        else:
            assert self.current_high is not None and self.current_low is not None
            self.current_high = max(self.current_high, high)
            self.current_low = min(self.current_low, low)
        if self.previous_high is None or self.previous_low is None:
            return None
        return self.previous_high, self.previous_low

    def reset(self) -> None:
        """Clear all aggregation state."""
        self.bucket = None
        self.current_high = None
        self.current_low = None
        self.previous_high = None
        self.previous_low = None


def ratio_ochl_value(
    open_price: float,
    close_price: float,
    previous_value: float | None,
    previous_high: float,
    previous_low: float,
    recursive: bool,
) -> float:
    """Calculate one Ratio OCHL Averager value using the source recurrence."""
    anchor = previous_value if recursive and previous_value is not None else open_price
    price_range = previous_high - previous_low
    if price_range <= 0:
        ratio = 1.0 if close_price != anchor else 0.0
    else:
        ratio = min(abs(close_price - anchor) / price_range, 1.0)
    prior = close_price if previous_value is None else previous_value
    return ratio * close_price + (1.0 - ratio) * prior


def crossover_direction(
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
) -> SignalDirection | None:
    """Return the source long or short direction only on a true crossover."""
    if previous_fast is None or previous_slow is None:
        return None
    if previous_fast <= previous_slow and fast > slow:
        return SignalDirection.LONG
    if previous_fast >= previous_slow and fast < slow:
        return SignalDirection.SHORT
    return None


def first_exit_reason(
    direction: SignalDirection,
    entry_price: float,
    open_price: float,
    high_price: float,
    low_price: float,
    price_increment: float,
    stop_loss_ticks: int,
    take_profit_ticks: int,
) -> ExitReason | None:
    """Return the first enabled stop or target touched under Pine's bar path model."""
    stop_distance = stop_loss_ticks * price_increment
    target_distance = take_profit_ticks * price_increment
    if direction is SignalDirection.LONG:
        stop_hit = stop_loss_ticks > 0 and low_price <= entry_price - stop_distance
        target_hit = take_profit_ticks > 0 and high_price >= entry_price + target_distance
        high_reason = ExitReason.TAKE_PROFIT
        low_reason = ExitReason.STOP_LOSS
    else:
        stop_hit = stop_loss_ticks > 0 and high_price >= entry_price + stop_distance
        target_hit = take_profit_ticks > 0 and low_price <= entry_price - target_distance
        high_reason = ExitReason.STOP_LOSS
        low_reason = ExitReason.TAKE_PROFIT
    if not stop_hit and not target_hit:
        return None
    if stop_hit and target_hit:
        return high_reason if abs(open_price - high_price) < abs(open_price - low_price) else low_reason
    return ExitReason.STOP_LOSS if stop_hit else ExitReason.TAKE_PROFIT


class DynamicRatioOCHLCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dynamic Ratio OCHL crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    resolution1_minutes: PositiveInt = 600
    resolution2_minutes: PositiveInt = 1440
    stop_loss_ticks: PositiveInt = 500
    take_profit_ticks: int = 2500
    recursive: bool = False
    strategy_enabled: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class DynamicRatioOCHLCrossover(Strategy):
    """Trade FMZ strategy 431893 from completed three-minute bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source 100% of account balance allocation is replaced
    by ``order_fraction`` of ``initial_capital x leverage``. An opposite crossover closes
    the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    tick stop (now required, at least one tick) and tick target are checked from the
    actual average entry price on completed bars, also while ``strategy_enabled`` is
    false; a triggered exit latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    required stop and exit latch.
    """

    def __init__(self, config: DynamicRatioOCHLCrossoverConfig) -> None:
        if config.resolution1_minutes >= config.resolution2_minutes:
            raise ValueError("Resolution 1 must be shorter than resolution 2")
        if config.stop_loss_ticks < 1 or config.take_profit_ticks < 0:
            raise ValueError("stop_loss_ticks must be positive and take_profit_ticks non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.fast_range = HigherTimeframeRange(config.resolution1_minutes)
        self.slow_range = HigherTimeframeRange(config.resolution2_minutes)
        self.fast_value: float | None = None
        self.slow_value: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[SignalDirection, float] | None = None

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
            self._update_values(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        previous_fast = self.fast_value
        previous_slow = self.slow_value
        self._update_values(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._source_risk_hit(bar)):
            if self._latch_exit(in_position):
                return
        if self.fast_value is None or self.slow_value is None or not self.config.strategy_enabled:
            return
        direction = crossover_direction(
            previous_fast,
            previous_slow,
            self.fast_value,
            self.slow_value,
        )
        if direction is not None:
            self._enter_or_reverse(direction, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(direction, price)

    def _update_values(self, bar: Bar) -> None:
        """Update both higher-timeframe ranges and source recurrences."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        fast_range = self.fast_range.update(bar.ts_event, high, low)
        slow_range = self.slow_range.update(bar.ts_event, high, low)
        if fast_range is not None:
            self.fast_value = ratio_ochl_value(
                open_price,
                close,
                self.fast_value,
                fast_range[0],
                fast_range[1],
                self.config.recursive,
            )
        if slow_range is not None:
            self.slow_value = ratio_ochl_value(
                open_price,
                close,
                self.slow_value,
                slow_range[0],
                slow_range[1],
                self.config.recursive,
            )

    def _source_risk_hit(self, bar: Bar) -> bool:
        """Return whether the source stop or profit target is touched from the actual fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        position = positions[0]
        direction = SignalDirection.LONG if position.is_long else SignalDirection.SHORT
        reason = first_exit_reason(
            direction,
            float(position.avg_px_open),
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            self.instrument.price_increment.as_double(),
            self.config.stop_loss_ticks,
            self.config.take_profit_ticks,
        )
        return reason is not None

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

    def _enter_or_reverse(self, direction: SignalDirection, reference_price: float) -> None:
        """Preserve Pine's no-pyramiding entry; reverse by closing first, then opening."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction is SignalDirection.LONG and is_long) or (
            direction is SignalDirection.SHORT and is_short
        ):
            return
        if self._has_pending_orders():
            return
        if is_long or is_short:
            # Never open the new side while the opposite position is still live.
            self._deferred_entry = (direction, reference_price)
            self._close_position()
            return
        self._submit_entry(direction, reference_price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: SignalDirection, reference_price: float) -> None:
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume a flat account."""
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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_range.reset()
        self.slow_range.reset()
        self.fast_value = None
        self.slow_value = None
        self._exit_pending = False
        self._deferred_entry = None
