from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.contingent_orders import contingent_orders
from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _cross_direction(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> str | None:
    """Return the Pine crossover direction for the current confirmed bar."""
    if previous_fast <= previous_slow and current_fast > current_slow:
        return "long"
    if previous_fast >= previous_slow and current_fast < current_slow:
        return "short"
    return None


def _is_before_square_off(ts_event: int, exit_hour: int, exit_minute: int) -> bool:
    """Return whether a UTC bar timestamp is before the daily square-off time."""
    timestamp = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
    return (timestamp.hour, timestamp.minute) < (exit_hour, exit_minute)


def _exit_levels(
    direction: str,
    close: float,
    stop_loss_points: float,
    take_profit_points: float,
) -> tuple[float | None, float | None]:
    """Return valid stop-loss and take-profit prices as ``(stop, target)``."""
    if direction == "long":
        stop = close - stop_loss_points
        target = close + take_profit_points
    else:
        stop = close + stop_loss_points
        target = close - take_profit_points
    return (stop if stop > 0.0 else None, target if target > 0.0 else None)


class MaCrossoverConfig(StrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_period: PositiveInt = 15
    fast_period: PositiveInt = 9
    intraday: bool = True
    exit_hour: int = 15
    exit_minute: int = 20
    take_profit_points: PositiveFloat = 200.0
    stop_loss_points: PositiveFloat = 100.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class MaCrossover(Strategy):
    """Trade confirmed hourly EMA crossovers with fixed price-point exits."""

    def __init__(self, config: MaCrossoverConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast EMA period must be shorter than the slow EMA period")
        if not 0 <= config.exit_hour <= 23:
            raise ValueError("The exit hour must be between 0 and 23")
        if not 0 <= config.exit_minute <= 59:
            raise ValueError("The exit minute must be between 0 and 59")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(config.fast_period)
        self._slow = ExponentialMovingAverage(config.slow_period)
        self._previous_values: tuple[float, float] | None = None
        self._pending_entry: tuple[str, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous = self._previous_values
        current = self._update_indicators(bar)
        if previous is None or current is None or self._has_inflight_orders():
            return

        before_square_off = _is_before_square_off(
            bar.ts_event,
            self.config.exit_hour,
            self.config.exit_minute,
        )
        if self.config.intraday and not before_square_off:
            self._pending_entry = None
            self.cancel_all_orders(self.config.instrument_id)
            if not self.portfolio.is_flat(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        direction = _cross_direction(previous[0], previous[1], current[0], current[1])
        if direction is None:
            return
        if direction == "long" and self.portfolio.is_net_long(self.config.instrument_id):
            return
        if direction == "short" and self.portfolio.is_net_short(self.config.instrument_id):
            return

        close = bar.close.as_double()
        if self.portfolio.is_flat(self.config.instrument_id):
            self._submit_bracket(direction, close)
            return

        # Pine reverses an opposite position before attaching exits to the new entry.
        self._pending_entry = (direction, close)
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Submit a queued reversal after the previous position is confirmed closed."""
        if self._pending_entry is None or self.instrument is None:
            return
        direction, reference_close = self._pending_entry
        self._pending_entry = None
        self._submit_bracket(direction, reference_close)

    def _update_indicators(self, bar: Bar) -> tuple[float, float] | None:
        """Update both EMAs and return their values after warm-up is complete."""
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return None
        values = (float(self._fast.value), float(self._slow.value))
        self._previous_values = values
        return values

    def _has_inflight_orders(self) -> bool:
        """Return whether an order command is still awaiting venue confirmation."""
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _submit_bracket(self, direction: str, reference_close: float) -> None:
        """Submit one market entry with source-priced contingent exits."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity)
            stop, target = _exit_levels(
                direction,
                reference_close,
                self.config.stop_loss_points,
                self.config.take_profit_points,
            )
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction == "long" else OrderSide.SELL,
                quantity=quantity,
                sl_trigger_price=self.instrument.make_price(stop) if stop is not None else None,
                tp_price=self.instrument.make_price(target) if target is not None else None,
                tp_post_only=False,
            )
        except ValueError as exc:
            self.log.error(f"Unable to create source bracket order: {exc}")
            return

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_values = None
        self._pending_entry = None
