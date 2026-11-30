from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "momentum-td-reversal"


@dataclass(frozen=True)
class TdReversalSignal:
    """Return the completed-bar TD setup state used by the strategy."""

    source: float
    long_entry: bool
    short_entry: bool
    bars_since_above: int | None
    bars_since_below: int | None


class TdReversalState:
    """Reproduce the Pine barssince-based TD entry conditions."""

    def __init__(self, bars_count: int, use_linear_regression: bool, lr_length: int) -> None:
        if bars_count <= 0:
            raise ValueError("bars_count must be positive")
        if lr_length <= 0:
            raise ValueError("lr_length must be positive")
        self.bars_count = bars_count
        self.use_linear_regression = use_linear_regression
        self.lr_length = lr_length
        self._closes: deque[float] = deque(maxlen=max(lr_length, 1))
        self._sources: deque[float] = deque(maxlen=5)
        self._bars_since_above: int | None = None
        self._bars_since_below: int | None = None

    def update(self, close: float) -> TdReversalSignal | None:
        """Consume one completed close and return a signal once src[4] exists."""
        if not isfinite(close) or close <= 0.0:
            raise ValueError("close must be finite and positive")
        self._closes.append(close)
        if self.use_linear_regression and len(self._closes) < self.lr_length:
            return None
        source = self._linear_regression_endpoint() if self.use_linear_regression else close
        self._sources.append(source)
        if len(self._sources) < 5:
            return None

        previous = self._sources[0]
        is_above = source > previous
        is_below = source < previous
        self._bars_since_above = self._next_barssince(self._bars_since_above, is_above)
        self._bars_since_below = self._next_barssince(self._bars_since_below, is_below)

        long_counts = {
            self.bars_count,
            self.bars_count + 4,
            self.bars_count + 5,
            self.bars_count + 6,
            self.bars_count + 7,
        }
        # The source omits sellovershoot1 from enterShort, so count + 5 is excluded.
        short_counts = {
            self.bars_count,
            self.bars_count + 4,
            self.bars_count + 6,
            self.bars_count + 7,
        }
        return TdReversalSignal(
            source=source,
            long_entry=is_below and self._bars_since_above in long_counts,
            short_entry=is_above and self._bars_since_below in short_counts,
            bars_since_above=self._bars_since_above,
            bars_since_below=self._bars_since_below,
        )

    @staticmethod
    def _next_barssince(previous: int | None, condition: bool) -> int | None:
        """Return Pine-compatible bars since condition, including an unknown prefix."""
        if condition:
            return 0
        return None if previous is None else previous + 1

    def _linear_regression_endpoint(self) -> float:
        """Return Pine linreg(source, length, 0) at the latest bar."""
        values = list(self._closes)[-self.lr_length :]
        if self.lr_length == 1:
            return values[0]
        mean_x = (self.lr_length - 1) / 2.0
        mean_y = sum(values) / self.lr_length
        denominator = sum((index - mean_x) ** 2 for index in range(self.lr_length))
        slope = sum(
            (index - mean_x) * (value - mean_y) for index, value in enumerate(values)
        ) / denominator
        intercept = mean_y - slope * mean_x
        return intercept + slope * (self.lr_length - 1)

    def reset(self) -> None:
        """Clear all rolling source and barssince state."""
        self._closes.clear()
        self._sources.clear()
        self._bars_since_above = None
        self._bars_since_below = None


class PointExitState:
    """Track tick-based fixed and trailing exits for one directional position."""

    def __init__(
        self,
        take_profit_points: int,
        stop_loss_points: int,
        trailing_stop_points: int,
        trailing_offset_points: int,
    ) -> None:
        values = (
            take_profit_points,
            stop_loss_points,
            trailing_stop_points,
            trailing_offset_points,
        )
        if any(value < 0 for value in values):
            raise ValueError("exit point values must be non-negative")
        self.take_profit_points = take_profit_points
        self.stop_loss_points = stop_loss_points
        self.trailing_stop_points = trailing_stop_points
        self.trailing_offset_points = trailing_offset_points
        self.side = 0
        self.entry_price: float | None = None
        self.best_price: float | None = None
        self.trailing_active = False

    def activate(self, side: int, entry_price: float) -> None:
        """Start exit tracking; side is 1 for long and -1 for short."""
        if side not in (-1, 1):
            raise ValueError("side must be 1 or -1")
        if not isfinite(entry_price) or entry_price <= 0.0:
            raise ValueError("entry_price must be finite and positive")
        self.side = side
        self.entry_price = entry_price
        self.best_price = entry_price
        self.trailing_active = self.trailing_offset_points == 0

    def evaluate(self, high: float, low: float, tick_size: float) -> str | None:
        """Return stop_loss, take_profit, trailing_stop, or None for a completed bar."""
        if self.side == 0 or self.entry_price is None or self.best_price is None:
            return None
        if tick_size <= 0.0 or not isfinite(tick_size):
            raise ValueError("tick_size must be finite and positive")
        if high < low or not isfinite(high) or not isfinite(low):
            raise ValueError("bar prices must be finite and ordered")

        if self.side > 0:
            if self.stop_loss_points and low <= self.entry_price - self.stop_loss_points * tick_size:
                return "stop_loss"
            if self.take_profit_points and high >= self.entry_price + self.take_profit_points * tick_size:
                return "take_profit"
            activation = self.entry_price + self.trailing_offset_points * tick_size
            if high >= activation:
                self.trailing_active = True
            if self.trailing_active and self.trailing_stop_points:
                stop = self.best_price - self.trailing_stop_points * tick_size
                if low <= stop:
                    return "trailing_stop"
            self.best_price = max(self.best_price, high)
        else:
            if self.stop_loss_points and high >= self.entry_price + self.stop_loss_points * tick_size:
                return "stop_loss"
            if self.take_profit_points and low <= self.entry_price - self.take_profit_points * tick_size:
                return "take_profit"
            activation = self.entry_price - self.trailing_offset_points * tick_size
            if low <= activation:
                self.trailing_active = True
            if self.trailing_active and self.trailing_stop_points:
                stop = self.best_price + self.trailing_stop_points * tick_size
                if high >= stop:
                    return "trailing_stop"
            self.best_price = min(self.best_price, low)
        return None

    def reset(self) -> None:
        """Clear the active position lifecycle."""
        self.side = 0
        self.entry_price = None
        self.best_price = None
        self.trailing_active = False


class MomentumTdReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Momentum TD Reversal migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    bars_count: PositiveInt = 9
    use_linear_regression: bool = False
    linear_regression_length: PositiveInt = 13
    take_profit_points: int = 0
    stop_loss_points: int = 0
    trailing_stop_points: int = 100
    trailing_offset_points: int = 0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumTdReversal(Strategy):
    """Trade both TD reversal directions with source-compatible point exits.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    point exits are tracked from the actual average entry (``avg_px_open``), so they
    are rebuilt after a restart; the trailing stop (``trailing_stop_points`` >= 1) is
    the always-on loss exit. Exits latch: cancel open orders and keep closing
    reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, average-entry exits and exit latch.
    """

    def __init__(self, config: MomentumTdReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.trailing_stop_points < 1:
            raise ValueError("trailing_stop_points must be >= 1 (always-on loss exit)")
        required_bars = config.linear_regression_length + 4 if config.use_linear_regression else 5
        if timedelta(days=config.warmup_days) < config.bar_type.spec.timedelta * required_bars:
            raise ValueError("warmup_days does not cover the source history requirement")
        self.instrument: Instrument | None = None
        self.signal_state = TdReversalState(
            config.bars_count,
            config.use_linear_regression,
            config.linear_regression_length,
        )
        self.exit_state = PointExitState(
            config.take_profit_points,
            config.stop_loss_points,
            config.trailing_stop_points,
            config.trailing_offset_points,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start, None, 0, None, None)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.signal_state.update(data.close.as_double())

    # WebStorm models Cython's cpdef void return differently from Python None.
    # noinspection PyMethodOverriding
    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        signal = self.signal_state.update(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current_side = self._current_side()
        exit_now = False
        if current_side and not self._exit_pending:
            if self.exit_state.side != current_side:
                # Start (or rebuild after a restart) from the actual average entry.
                entry_price = self._avg_entry()
                if entry_price <= 0.0:
                    exit_now = True
                else:
                    self.exit_state.activate(current_side, entry_price)
            if not exit_now:
                exit_now = self.exit_state.evaluate(
                    bar.high.as_double(),
                    bar.low.as_double(),
                    self.instrument.price_increment.as_double(),
                ) is not None
        elif current_side == 0 and not self._has_pending():
            self.exit_state.reset()
        if self._exit_pending or exit_now:
            self.exit_state.reset()
            if self._latch_exit(current_side != 0):
                return
            current_side = 0

        if signal is None or self._has_pending():
            return
        if signal.long_entry and current_side <= 0:
            self._stage(OrderSide.BUY, close, opposite_open=current_side < 0)
        elif signal.short_entry and current_side >= 0:
            self._stage(OrderSide.SELL, close, opposite_open=current_side > 0)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.exit_state.reset()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signal_state.reset()
        self.exit_state.reset()

    def on_reset(self) -> None:
        self.signal_state.reset()
        self.exit_state.reset()
        self._exit_pending = False
        self._deferred_entry = None
