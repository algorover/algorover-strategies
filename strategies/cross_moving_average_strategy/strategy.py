from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RollingSma:
    """Calculate a full-window simple moving average."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        self._values: deque[float] = deque(maxlen=length)
        self._length = length

    def update(self, value: float) -> float | None:
        """Consume one finite value and return the initialized average."""
        if not isfinite(value):
            raise ValueError("SMA input must be finite")
        self._values.append(value)
        if len(self._values) < self._length:
            return None
        return sum(self._values) / self._length


class RollingVwma:
    """Calculate a full-window volume-weighted moving average."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("length must be positive")
        self._prices: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self._length = length

    def update(self, price: float, volume: float) -> float | None:
        """Consume one price-volume pair and return the initialized average."""
        if not isfinite(price) or not isfinite(volume) or volume < 0.0:
            raise ValueError("VWMA inputs must be finite and volume must be non-negative")
        self._prices.append(price)
        self._volumes.append(volume)
        if len(self._prices) < self._length:
            return None
        volume_sum = sum(self._volumes)
        if volume_sum == 0.0:
            return None
        weighted_sum = sum(price_value * volume_value for price_value, volume_value in zip(self._prices, self._volumes))
        return weighted_sum / volume_sum


class MovingAverageCrossState:
    """Reproduce completed-bar VWMA/SMA crosses and the source signal delay."""

    def __init__(self, fast_length: int, slow_length: int, entry_delay: int) -> None:
        if fast_length < 1 or slow_length < 1:
            raise ValueError("moving-average lengths must be positive")
        if entry_delay < 0:
            raise ValueError("entry_delay must be non-negative")
        self._fast = RollingVwma(fast_length)
        self._slow = RollingSma(slow_length)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._delay = entry_delay
        self._signals: deque[str | None] = deque(maxlen=entry_delay + 1)

    def update(self, close: float, volume: float) -> str | None:
        """Return LONG or SHORT exactly the configured number of bars after a cross."""
        fast = self._fast.update(close, volume)
        slow = self._slow.update(close)
        current_signal = None
        if fast is not None and slow is not None and self._previous_fast is not None and self._previous_slow is not None:
            if fast > slow and self._previous_fast <= self._previous_slow:
                current_signal = "LONG"
            elif fast < slow and self._previous_fast >= self._previous_slow:
                current_signal = "SHORT"
        if fast is not None and slow is not None:
            self._previous_fast = fast
            self._previous_slow = slow
        self._signals.append(current_signal)
        if len(self._signals) <= self._delay:
            return None
        return self._signals[0]


@dataclass(frozen=True)
class ExitLevels:
    """Hold fixed price levels derived from the entry price and tick offsets."""

    take_profit: float
    stop_loss: float


def exit_levels(
    *,
    direction: str,
    entry_price: float,
    price_increment: float,
    take_profit_ticks: float,
    stop_loss_ticks: float,
) -> ExitLevels:
    """Convert Pine profit and loss tick offsets into absolute price levels."""
    if direction not in {"LONG", "SHORT"}:
        raise ValueError("direction must be LONG or SHORT")
    if min(entry_price, price_increment, take_profit_ticks, stop_loss_ticks) <= 0.0:
        raise ValueError("entry price, tick size, and exit offsets must be positive")
    profit_offset = price_increment * take_profit_ticks
    loss_offset = price_increment * stop_loss_ticks
    if direction == "LONG":
        return ExitLevels(entry_price + profit_offset, entry_price - loss_offset)
    return ExitLevels(entry_price - profit_offset, entry_price + loss_offset)


def exit_triggered(direction: str, levels: ExitLevels, *, high: float, low: float) -> bool:
    """Return whether a completed bar touched either fixed protective level."""
    if direction == "LONG":
        return high >= levels.take_profit or low <= levels.stop_loss
    if direction == "SHORT":
        return low <= levels.take_profit or high >= levels.stop_loss
    raise ValueError("direction must be LONG or SHORT")


class CrossMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ cross moving-average strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 3
    slow_length: PositiveInt = 266
    entry_delay: int = 3
    take_profit_ticks: PositiveFloat = 10000.0
    stop_loss_ticks: PositiveFloat = 2000.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.46
    warmup_days: PositiveInt = 1


class CrossMovingAverageStrategy(Strategy):
    """Trade delayed VWMA/SMA crosses with fixed tick-based protective exits."""

    def __init__(self, config: CrossMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if config.entry_delay < 0:
            raise ValueError("entry_delay must be non-negative")
        required_bars = max(config.fast_length, config.slow_length) + config.entry_delay + 1
        required_warmup = config.bar_type.spec.timedelta * required_bars
        available_warmup = timedelta(days=config.warmup_days)
        if available_warmup < required_warmup:
            raise ValueError(f"warmup_days only provides {available_warmup}, need at least {required_warmup}")
        self.instrument: Instrument | None = None
        self.signal_state = MovingAverageCrossState(config.fast_length, config.slow_length, config.entry_delay)
        self._direction: str | None = None
        self._exit_levels: ExitLevels | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._sync_exit_levels(
            is_long=is_long,
            is_short=is_short,
            entry_price=bar.open.as_double(),
        )
        if self._direction is not None and self._exit_levels is not None:
            if exit_triggered(
                self._direction,
                self._exit_levels,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_exit_levels()
                self._update_signal(bar)
                return

        signal = self._update_signal(bar)
        if signal is None or self._has_pending_orders():
            return
        if signal == "LONG" and not is_long:
            self._submit_entry(OrderSide.BUY, bar.close.as_double(), reverse=is_short)
        elif signal == "SHORT" and not is_short:
            self._submit_entry(OrderSide.SELL, bar.close.as_double(), reverse=is_long)

    def _update_signal(self, bar: Bar) -> str | None:
        return self.signal_state.update(bar.close.as_double(), bar.volume.as_double())

    def _sync_exit_levels(self, *, is_long: bool, is_short: bool, entry_price: float) -> None:
        """Initialize exits from the next-bar open used for market fills in bar backtests."""
        if not is_long and not is_short:
            self._clear_exit_levels()
            return
        direction = "LONG" if is_long else "SHORT"
        if self._direction == direction and self._exit_levels is not None:
            return
        self._direction = direction
        self._exit_levels = exit_levels(
            direction=direction,
            entry_price=entry_price,
            price_increment=self.instrument.price_increment.as_double(),
            take_profit_ticks=float(self.config.take_profit_ticks),
            stop_loss_ticks=float(self.config.stop_loss_ticks),
        )

    def _clear_exit_levels(self) -> None:
        self._direction = None
        self._exit_levels = None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        closing_quantity = 0.0
        if reverse:
            closing_quantity = sum(float(position.quantity) for position in self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            ))
        quantity = self._qty(price, closing_quantity=closing_quantity)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))

    def _qty(self, price: float, *, closing_quantity: float = 0.0):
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
            target_quantity = float(quantity)
            if closing_quantity:
                quantity = round_order_quantity(
                    raw_quantity=target_quantity + closing_quantity,
                    rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
                )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="cross-moving-average-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cross-moving-average-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": float(quantity) * price * float(self.instrument.multiplier),
                     "target_actual_notional": minimums.actual_notional,
                     "target_quantity": target_quantity, "closing_quantity": closing_quantity,
                     "submitted_notional": float(quantity) * price * float(self.instrument.multiplier)},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._clear_exit_levels()

    def on_reset(self) -> None:
        self.signal_state = MovingAverageCrossState(
            self.config.fast_length,
            self.config.slow_length,
            self.config.entry_delay,
        )
        self._clear_exit_levels()
