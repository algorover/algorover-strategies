from __future__ import annotations

from collections import deque
from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-signal-trend-tracking-strategy"


def ema_position(
    ema: float,
    high: float,
    low: float,
    previous_high: float | None,
    previous_low: float | None,
    previous_close: float | None,
    previous_position: int,
) -> int:
    """Return the persistent state produced by the FMZ EMA bar rule."""
    if previous_high is None or previous_low is None or previous_close is None:
        return previous_position
    highest = max(high, previous_high)
    lowest = min(low, previous_low)
    reference = lowest if lowest > ema or highest < ema else highest
    if reference > previous_close:
        return -1
    if reference < previous_close:
        return 1
    return previous_position


def ac_position(
    signal_two_bars_ago: float | None,
    signal_one_bar_ago: float | None,
    previous_position: int,
) -> int:
    """Return the persistent AC state using the source's one-bar-delayed cross."""
    if signal_two_bars_ago is None or signal_one_bar_ago is None:
        return previous_position
    if signal_two_bars_ago < 0.0 and signal_one_bar_ago > 0.0:
        return 1
    if signal_two_bars_ago > 0.0 and signal_one_bar_ago < 0.0:
        return -1
    return previous_position


def combined_signal(ema_state: int, ac_state: int, reverse: bool) -> int:
    """Combine both persistent states and apply the optional source reversal."""
    signal = ema_state if ema_state == ac_state and ema_state in {-1, 1} else 0
    return -signal if reverse else signal


def simple_average(values: deque[float], length: int) -> float | None:
    """Return the trailing simple average or None until the window is full."""
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


def weighted_average(values: deque[float], length: int) -> float | None:
    """Return Pine-style WMA with the newest observation receiving most weight."""
    if len(values) < length:
        return None
    window = list(values)[-length:]
    denominator = length * (length + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


class DualSignalTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-signal trend-tracking strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    slow_length: PositiveInt = 34
    fast_length: PositiveInt = 5
    ma_length: PositiveInt = 15
    ema_length: PositiveInt = 15
    wma_length: PositiveInt = 15
    use_wma: bool = True
    use_ma: bool = False
    use_ema: bool = False
    reverse: bool = False
    start_day: PositiveInt = 1
    start_month: PositiveInt = 1
    start_year: PositiveInt = 2005
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0146719


class DualSignalTrendTracking(Strategy):
    """Bar-based migration of FMZ strategy 430896.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A zero combined signal closes reduce-only; an opposite
    signal closes reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a completed bar breaches the percentage
    from the actual average entry price, then latches (cancel open orders, keep closing)
    until flat with nothing pending; the persistent combined signal may not re-open the
    stopped direction until it changes.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and post-stop re-entry block.
    """

    def __init__(self, config: DualSignalTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("AC fast length must be less than slow length")
        try:
            start = datetime(
                config.start_year,
                config.start_month,
                config.start_day,
                tzinfo=UTC,
            )
        except ValueError as exc:
            raise ValueError("The configured start date is invalid") from exc

        self.instrument: Instrument | None = None
        self.start_time_ns = int(start.timestamp() * 1_000_000_000)
        self.price_ema = ExponentialMovingAverage(config.length)
        self.ac_ema = ExponentialMovingAverage(config.ema_length)
        self.hl2_values: deque[float] = deque(maxlen=config.slow_length)
        self.ac_values: deque[float] = deque(maxlen=config.fast_length)
        self.residual_values: deque[float] = deque(
            maxlen=max(config.ma_length, config.wma_length),
        )
        self.signal_values: deque[float | None] = deque(maxlen=2)
        self.ema_state = 0
        self.ac_state = 0
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._blocked_direction = 0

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.price_ema.update_raw(close)
        if self.price_ema.initialized:
            self.ema_state = ema_position(
                self.price_ema.value,
                high,
                low,
                self.previous_high,
                self.previous_low,
                self.previous_close,
                self.ema_state,
            )

        signal = self._update_ac((high + low) / 2.0)
        older_signal = self.signal_values[0] if len(self.signal_values) == 2 else None
        newer_signal = self.signal_values[1] if len(self.signal_values) == 2 else None
        self.ac_state = ac_position(older_signal, newer_signal, self.ac_state)
        self.signal_values.append(signal)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        if not trade:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position = self._position()
        in_position = position != "FLAT"
        stop_hit = in_position and self._stop_hit(high, low, is_long=position == "LONG")
        if stop_hit:
            self._blocked_direction = 1 if position == "LONG" else -1
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position = "FLAT"
        if self._has_pending_orders():
            return
        signal_direction = combined_signal(
            self.ema_state,
            self.ac_state,
            self.config.reverse,
        )
        if bar.ts_event <= self.start_time_ns:
            signal_direction = 0
        if signal_direction != self._blocked_direction:
            self._blocked_direction = 0
        self._apply_signal(signal_direction, position, close)

    def _update_ac(self, hl2: float) -> float | None:
        self.hl2_values.append(hl2)
        fast_average = simple_average(self.hl2_values, self.config.fast_length)
        slow_average = simple_average(self.hl2_values, self.config.slow_length)
        if fast_average is None or slow_average is None:
            return None

        ac_value = fast_average - slow_average
        self.ac_values.append(ac_value)
        smoothed_ac = simple_average(self.ac_values, self.config.fast_length)
        if smoothed_ac is None:
            return None

        residual = ac_value - smoothed_ac
        self.residual_values.append(residual)
        self.ac_ema.update_raw(residual)
        if self.config.use_wma:
            return weighted_average(self.residual_values, self.config.wma_length)
        if self.config.use_ma:
            return simple_average(self.residual_values, self.config.ma_length)
        if self.config.use_ema and self.ac_ema.initialized:
            return self.ac_ema.value
        return None

    def _apply_signal(self, signal_direction: int, position: str, price: float) -> None:
        if signal_direction == 0:
            if position != "FLAT":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signal_direction == self._blocked_direction:
            # A stop-loss exit is not re-opened by the same persistent signal.
            return
        side = OrderSide.BUY if signal_direction == 1 else OrderSide.SELL
        if (side == OrderSide.BUY and position == "LONG") or (
            side == OrderSide.SELL and position == "SHORT"
        ):
            return
        if position != "FLAT":
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.price_ema.reset()
        self.ac_ema.reset()
        self.hl2_values.clear()
        self.ac_values.clear()
        self.residual_values.clear()
        self.signal_values.clear()
        self.ema_state = 0
        self.ac_state = 0
        self.previous_high = None
        self.previous_low = None
        self.previous_close = None
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_direction = 0
