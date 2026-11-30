from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Sma:
    """Maintain a Pine-compatible simple moving average."""

    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)


class _WilderAtr:
    """Calculate ATR using Pine's Wilder RMA seeding rules."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._true_ranges: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) < self._period:
                return None
            self.value = sum(self._true_ranges) / self._period
        else:
            self.value = (self.value * (self._period - 1) + true_range) / self._period
        return self.value


class _FmzSupertrend:
    """Reproduce the recursive bands from the FMZ Pine source."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self._atr = _WilderAtr(atr_period)
        self._factor = factor
        self._previous_close: float | None = None
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> int | None:
        atr = self._atr.update(high, low, close)
        if atr is None:
            self._previous_close = close
            return None
        middle = (high + low) / 2.0
        up = middle - self._factor * atr
        down = middle + self._factor * atr
        previous_up = self.trend_up
        previous_down = self.trend_down
        previous_close = self._previous_close

        if previous_close is not None and previous_up is not None and previous_close > previous_up:
            self.trend_up = max(up, previous_up)
        else:
            self.trend_up = up
        if previous_close is not None and previous_down is not None and previous_close < previous_down:
            self.trend_down = min(down, previous_down)
        else:
            self.trend_down = down

        if previous_down is not None and close > previous_down:
            self.direction = 1
        elif previous_up is not None and close < previous_up:
            self.direction = -1
        self._previous_close = close
        return self.direction


@dataclass
class _Aggregate:
    bucket: int
    high: float
    low: float
    close: float


class _HigherTimeframe:
    """Aggregate source bars and expose the latest confirmed higher-timeframe bar."""

    def __init__(self, minutes: int) -> None:
        self._interval_ns = minutes * 60 * 1_000_000_000
        self._aggregate: _Aggregate | None = None

    def update(self, bar: Bar) -> tuple[float, float, float] | None:
        # Event timestamps mark bar ends, so an exact boundary belongs to the bucket just closed.
        bucket = (bar.ts_event - 1) // self._interval_ns
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        completed: tuple[float, float, float] | None = None
        if self._aggregate is None:
            self._aggregate = _Aggregate(bucket, high, low, close)
        elif bucket != self._aggregate.bucket:
            completed = (
                self._aggregate.high,
                self._aggregate.low,
                self._aggregate.close,
            )
            self._aggregate = _Aggregate(bucket, high, low, close)
        else:
            self._aggregate.high = max(self._aggregate.high, high)
            self._aggregate.low = min(self._aggregate.low, low)
            self._aggregate.close = close

        if bar.ts_event % self._interval_ns == 0 and self._aggregate is not None:
            completed = (
                self._aggregate.high,
                self._aggregate.low,
                self._aggregate.close,
            )
            self._aggregate = None
        return completed


def _entry_signal(
    direction: int,
    previous_direction: int,
    main_direction: int,
    macd: float,
    signal_line: float,
) -> int:
    """Return 1 for long, -1 for short, and 0 when the FMZ entry is inactive."""
    if direction == 1 and previous_direction == -1 and main_direction == 1 and macd > signal_line:
        return 1
    if direction == -1 and previous_direction == 1 and main_direction == -1 and macd < signal_line:
        return -1
    return 0


STRATEGY_SLUG = "dual-moving-average-supertrend"


class DualMovingAverageSupertrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    main_timeframe_minutes: PositiveInt = 120
    supertrend_factor: PositiveFloat = 1.0
    atr_period: PositiveInt = 1
    take_profit_ticks: PositiveInt = 500
    stop_loss_ticks: PositiveInt = 400
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DualMovingAverageSupertrend(Strategy):
    """Trade FMZ 441065 dual-MA MACD filtering with two Supertrend horizons.

    The source runs on 5-minute bars and evaluates a confirmed 120-minute trend.
    Profit and loss distances retain Pine's tick-based ``strategy.exit`` semantics,
    measured from the actual average entry price of the open position.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy balance ``notional_fraction`` 0.1 maps to
    ``order_fraction`` 0.1 at leverage 1). An opposite signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The tick stop/target, and a position without a
    strategy position record, cancel open orders and latch reduce-only closes until flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    actual-fill tick exits and exit latch.
    """

    def __init__(self, config: DualMovingAverageSupertrendConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _Sma(int(config.fast_length))
        self._slow = _Sma(int(config.slow_length))
        self._signal = _Sma(int(config.signal_length))
        self._trend = _FmzSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._main_trend = _FmzSupertrend(
            int(config.atr_period),
            float(config.supertrend_factor),
        )
        self._higher = _HigherTimeframe(int(config.main_timeframe_minutes))
        self._latest_main_bar: tuple[float, float, float] | None = None
        self._previous_trend: int | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signal is None:
            return
        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signal > 0 and not is_long:
            side = OrderSide.BUY
        elif signal < 0 and not is_short:
            side = OrderSide.SELL
        else:
            return
        if self._has_pending():
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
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

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source tick target/stop from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        tick_size = self.instrument.price_increment.as_double()
        take_distance = int(self.config.take_profit_ticks) * tick_size
        stop_distance = int(self.config.stop_loss_ticks) * tick_size
        if is_long:
            return high >= entry + take_distance or low <= entry - stop_distance
        return low <= entry - take_distance or high >= entry + stop_distance

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal_line = self._signal.update(macd) if macd is not None else None

        direction = self._trend.update(high, low, close)
        completed = self._higher.update(bar)
        if completed is not None:
            self._latest_main_bar = completed
        main_direction = None
        if self._latest_main_bar is not None:
            main_direction = self._main_trend.update(*self._latest_main_bar)

        previous_direction = self._previous_trend
        if direction is not None:
            self._previous_trend = direction
        if (
            not trade
            or direction is None
            or previous_direction is None
            or main_direction is None
            or macd is None
            or signal_line is None
        ):
            return None
        return _entry_signal(direction, previous_direction, main_direction, macd, signal_line)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
