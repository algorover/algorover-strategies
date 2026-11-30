from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "double-moving-average-crossover"


def _ohlc4(open_price: float, high: float, low: float, close: float) -> float:
    """Return the four-price average used by both source indicators."""
    return (open_price + high + low + close) / 4.0


def _trade_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    *,
    inverted: bool,
) -> int:
    """Return 1 for a long reversal, -1 for a short reversal, or 0."""
    previous_direction = previous_fast >= previous_slow
    current_direction = fast >= slow
    if inverted:
        previous_direction = not previous_direction
        current_direction = not current_direction
    if not previous_direction and current_direction:
        return 1
    if previous_direction and not current_direction:
        return -1
    return 0


def _exit_prices(
    entry_price: float,
    take_profit_units: int,
    stop_loss_units: int,
    *,
    is_long: bool,
) -> tuple[float, float]:
    """Return fixed exit prices; one source unit represents 0.1 percent."""
    take_profit_fraction = take_profit_units / 1000.0
    stop_loss_fraction = stop_loss_units / 1000.0
    if is_long:
        return (
            entry_price * (1.0 + take_profit_fraction),
            entry_price * (1.0 - stop_loss_fraction),
        )
    return (
        entry_price * (1.0 - take_profit_fraction),
        entry_price * (1.0 + stop_loss_fraction),
    )


class _SourceMovingAverages:
    """Maintain the source EMA and SMA with Pine-compatible EMA seeding."""

    def __init__(self, fast_length: int, slow_length: int) -> None:
        self._alpha = 2.0 / (fast_length + 1.0)
        self._slow_length = slow_length
        self._slow_values: deque[float] = deque(maxlen=slow_length)
        self.fast: float | None = None
        self.slow: float | None = None

    def update(self, value: float) -> bool:
        if self.fast is None:
            self.fast = value
        else:
            self.fast = self._alpha * value + (1.0 - self._alpha) * self.fast
        self._slow_values.append(value)
        if len(self._slow_values) < self._slow_length:
            self.slow = None
            return False
        self.slow = sum(self._slow_values) / self._slow_length
        return True


class DoubleMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 15
    slow_ma_length: PositiveInt = 21
    invert_trade_direction: bool = False
    take_profit_units: int = 100
    stop_loss_units: int = 100
    trailing_stop_units: int = 0
    trailing_offset_units: int = 0
    warmup_days: PositiveInt = 22
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DoubleMovingAverageCrossover(Strategy):
    """Reverse on daily OHLC4 EMA/SMA crosses with source percentage exits.

    Strategy Refactor V3: the source fixed ``order_cash`` is replaced by the shared
    managed capital-fraction decision with the Runtime exposure snapshot (preset
    leverage 1 x order_fraction 1.0 of initial_capital 1000 keeps the source 1000 cash
    notional). A cross closes the opposite position reduce-only first and opens the new
    side only from ``on_position_closed`` once the account is flat with no pending
    orders. The source take-profit / stop-loss levels are kept (the stop can no longer
    be disabled); a triggered exit latches (cancel open orders, keep closing) until
    flat with nothing pending. A position without armed levels uses the actual
    average entry price.
    """

    def __init__(self, config: DoubleMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if int(config.take_profit_units) < 0:
            raise ValueError("Exit units must be non-negative")
        if not 1 <= int(config.stop_loss_units) < 1000:
            raise ValueError("stop_loss_units must be in [1, 1000)")
        if int(config.trailing_stop_units) != 0 or int(config.trailing_offset_units) != 0:
            raise ValueError("Trailing exits are unavailable in this bar-based port")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._averages = _SourceMovingAverages(
            int(config.fast_ma_length),
            int(config.slow_ma_length),
        )
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (in_position and self._exit_touched(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            is_long=is_long,
        ))
        if exit_now:
            self._clear_exit_prices()
            if self._latch_exit(in_position):
                self._advance_signal(bar)
                return
            is_long = is_short = in_position = False

        signal = self._advance_signal(bar)
        if signal == 0 or self._has_pending():
            return
        if (signal > 0 and is_long) or (signal < 0 and is_short):
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        close = bar.close.as_double()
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance_signal(self, bar: Bar) -> int:
        source = _ohlc4(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not self._averages.update(source):
            return 0
        assert self._averages.fast is not None
        assert self._averages.slow is not None
        fast = self._averages.fast
        slow = self._averages.slow
        signal = 0
        if self._previous_fast is not None and self._previous_slow is not None:
            signal = _trade_signal(
                self._previous_fast,
                self._previous_slow,
                fast,
                slow,
                inverted=bool(self.config.invert_trade_direction),
            )
        self._previous_fast = fast
        self._previous_slow = slow
        return signal

    def _arm_exit_prices(self, entry_price: float, *, is_long: bool) -> None:
        self._entry_price = entry_price
        self._take_profit_price, self._stop_loss_price = _exit_prices(
            entry_price,
            int(self.config.take_profit_units),
            int(self.config.stop_loss_units),
            is_long=is_long,
        )

    def _exit_touched(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._entry_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._arm_exit_prices(entry, is_long=is_long)
        # Compare in 0.1-percent units scaled by 1000 so an exact touch of the source
        # level is not missed through float rounding of the precomputed price.
        entry = self._entry_price
        take_profit = int(self.config.take_profit_units)
        stop_loss = int(self.config.stop_loss_units)
        if is_long:
            take_profit_hit = take_profit >= 1 and high * 1000.0 >= entry * (1000.0 + take_profit)
            stop_loss_hit = stop_loss >= 1 and low * 1000.0 <= entry * (1000.0 - stop_loss)
        else:
            take_profit_hit = take_profit >= 1 and low * 1000.0 <= entry * (1000.0 - take_profit)
            stop_loss_hit = stop_loss >= 1 and high * 1000.0 >= entry * (1000.0 + stop_loss)
        return take_profit_hit or stop_loss_hit

    def _clear_exit_prices(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._arm_exit_prices(price, is_long=side == OrderSide.BUY)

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
