from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineEma:
    """Calculate a Pine-compatible EMA with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class StcCalculator:
    """Implement the source's double stochastic STC calculation."""

    def __init__(self, length: int, fast_length: int, slow_length: int) -> None:
        self.length = length
        self.fast = _PineEma(fast_length)
        self.slow = _PineEma(slow_length)
        self._macd_window: deque[float] = deque(maxlen=length)
        self._first_smooth_window: deque[float] = deque(maxlen=length)
        self._first_stochastic = 0.0
        self._first_smooth: float | None = None
        self._second_stochastic = 0.0
        self._stc: float | None = None

    def update(self, close: float) -> float | None:
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        if fast is None or slow is None:
            return None

        macd = fast - slow
        self._macd_window.append(macd)
        low = min(self._macd_window)
        spread = max(self._macd_window) - low
        if spread > 0.0:
            self._first_stochastic = (macd - low) / spread * 100.0

        if self._first_smooth is None:
            self._first_smooth = self._first_stochastic
        else:
            self._first_smooth += 0.5 * (self._first_stochastic - self._first_smooth)
        self._first_smooth_window.append(self._first_smooth)

        smooth_low = min(self._first_smooth_window)
        smooth_spread = max(self._first_smooth_window) - smooth_low
        if smooth_spread > 0.0:
            self._second_stochastic = (
                (self._first_smooth - smooth_low) / smooth_spread * 100.0
            )

        if self._stc is None:
            self._stc = self._second_stochastic
        else:
            self._stc += 0.5 * (self._second_stochastic - self._stc)
        return self._stc

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self._macd_window.clear()
        self._first_smooth_window.clear()
        self._first_stochastic = 0.0
        self._first_smooth = None
        self._second_stochastic = 0.0
        self._stc = None


def update_atr_trailing_stop(
    *,
    close: float,
    previous_close: float | None,
    previous_stop: float | None,
    loss: float,
) -> float:
    """Return the recursive ATR stop using the source branch order."""
    if previous_close is None or previous_stop is None:
        return close - loss
    if close > previous_stop and previous_close > previous_stop:
        return max(previous_stop, close - loss)
    if close < previous_stop and previous_close < previous_stop:
        return min(previous_stop, close + loss)
    return close - loss if close > previous_stop else close + loss


def update_atr_position(
    *,
    close: float,
    previous_close: float | None,
    previous_stop: float | None,
    previous_position: int,
) -> int:
    """Return ``1``, ``-1``, or the unchanged ATR color state."""
    if previous_close is None or previous_stop is None:
        return previous_position
    if previous_close < previous_stop and close > previous_stop:
        return 1
    if previous_close > previous_stop and close < previous_stop:
        return -1
    return previous_position


def entry_direction(
    *,
    stc_signal: int,
    atr_position: int,
    close: float,
    moving_average: float | None,
) -> int:
    """Return the source entry direction as ``1``, ``-1``, or ``0``."""
    if moving_average is None:
        return 0
    if stc_signal == 1 and atr_position != -1 and close >= moving_average:
        return 1
    if stc_signal == -1 and atr_position == -1 and close < moving_average:
        return -1
    return 0


STRATEGY_SLUG = "stc-ma-atr-integrated-trend-strategy"


class StcMaAtrIntegratedTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 429472."""

    instrument_id: InstrumentId
    bar_type: BarType
    stc_length: PositiveInt = 12
    fast_length: PositiveInt = 26
    slow_length: PositiveInt = 50
    atr_period: PositiveInt = 5
    atr_multiplier: PositiveFloat = 3.5
    ma_period: PositiveInt = 200
    take_profit_atr_multiplier: PositiveFloat = 2.0
    stop_loss_multiplier: PositiveFloat = 1.0
    early_stop: bool = True
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186018
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.224


class StcMaAtrIntegratedTrendStrategy(Strategy):
    """Trade STC turns filtered by SMA direction and ATR stop color.

    Strategy Refactor V3 (2026-09-26): the fixed one-unit order (1 ETH) maps to the
    managed capital fraction (median ETHUSDT daily close 1860.175 over the benchmark
    window) and every opening order goes through the shared decision with the Runtime
    exposure snapshot. The source ATR stop-market and take-profit limit stay resting
    reduce-only orders. A reversal cancels them, closes reduce-only first and opens the
    new side only in ``on_position_closed`` once flat with nothing pending. The ATR-color
    early stop latches cancel + reduce-only close until flat with nothing pending; a
    position with neither recorded exit levels nor resting exit orders (e.g. after a
    restart) is closed through the same latch.
    """

    def __init__(self, config: StcMaAtrIntegratedTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float, float, float] | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period)
        self.stc = StcCalculator(
            int(config.stc_length),
            int(config.fast_length),
            int(config.slow_length),
        )
        self._closes: deque[float] = deque(maxlen=int(config.ma_period))
        self._previous_close: float | None = None
        self._previous_stc: float | None = None
        self._previous_stc_up: bool | None = None
        self._atr_stop: float | None = None
        self._atr_position = 0
        self._exit_orders_placed = False
        self._pending_exit_levels: tuple[float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        direction, close, atr_value = self._update_state(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position = self._open_position()
        if self._exit_pending:
            if self._latch_exit(position is not None):
                return
            position = None
        if position is None:
            if self._exit_orders_placed:
                self.cancel_all_orders(self.config.instrument_id)
            self._exit_orders_placed = False
            self._pending_exit_levels = None
            if self._has_pending_orders():
                return
            if direction != 0 and atr_value is not None and self._atr_stop is not None:
                self._enter(direction, close, atr_value, self._atr_stop)
            return

        is_long = position.is_long
        if not self._exit_orders_placed:
            if self._pending_exit_levels is not None:
                self._place_exit_orders(is_long, position.quantity.as_double())
            elif self._has_resting_exits():
                self._exit_orders_placed = True
            else:
                # Position without recorded exit levels or resting exits: close it.
                self._latch_exit(True)
                return

        should_reverse = (is_long and direction == -1) or (not is_long and direction == 1)
        atr_color_exit = bool(self.config.early_stop) and (
            (is_long and self._atr_position == -1)
            or (not is_long and self._atr_position != -1)
        )
        if should_reverse:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._exit_orders_placed = False
            self._pending_exit_levels = None
            if atr_value is not None and self._atr_stop is not None:
                # Close reduce-only first; the new side opens only once actually flat.
                self._deferred_entry = (direction, close, atr_value, self._atr_stop)
        elif atr_color_exit:
            self._exit_orders_placed = False
            self._pending_exit_levels = None
            self._latch_exit(True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _has_resting_exits(self) -> bool:
        return any(
            order.is_reduce_only
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _update_state(self, bar: Bar) -> tuple[int, float, float | None]:
        """Update all indicators and return ``(direction, close, ATR)``."""
        close = bar.close.as_double()
        self.atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        atr_value = self.atr.value if self.atr.initialized else None

        stc_value = self.stc.update(close)
        stc_signal = 0
        if stc_value is not None:
            if self._previous_stc is None:
                # Pine resolves the first comparison with an unavailable prior value to false.
                self._previous_stc_up = False
            else:
                stc_up = stc_value > self._previous_stc
                if self._previous_stc_up is not None and stc_up != self._previous_stc_up:
                    stc_signal = 1 if stc_up else -1
                self._previous_stc_up = stc_up
        self._previous_stc = stc_value

        self._closes.append(close)
        moving_average = (
            sum(self._closes) / int(self.config.ma_period)
            if len(self._closes) == int(self.config.ma_period)
            else None
        )

        if atr_value is not None:
            previous_stop = self._atr_stop
            self._atr_position = update_atr_position(
                close=close,
                previous_close=self._previous_close,
                previous_stop=previous_stop,
                previous_position=self._atr_position,
            )
            self._atr_stop = update_atr_trailing_stop(
                close=close,
                previous_close=self._previous_close,
                previous_stop=previous_stop,
                loss=float(self.config.atr_multiplier) * atr_value,
            )

        self._previous_close = close
        return (
            entry_direction(
                stc_signal=stc_signal,
                atr_position=self._atr_position,
                close=close,
                moving_average=moving_average,
            ),
            close,
            atr_value,
        )

    def _open_position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, direction: int, close: float, atr_value: float, atr_stop: float) -> bool:
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        quantity = self._qty(close)
        if quantity is None:
            return False
        self._pending_exit_levels = (
            close
            + (atr_stop - close) * float(self.config.stop_loss_multiplier),
            close
            + direction * atr_value * float(self.config.take_profit_atr_multiplier),
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        return True

    def _place_exit_orders(self, is_long: bool, open_quantity: float) -> None:
        assert self.instrument is not None
        assert self._pending_exit_levels is not None
        stop_price, take_profit_price = self._pending_exit_levels
        try:
            quantity = self.instrument.make_qty(open_quantity, round_down=True)
            trigger_price = self.instrument.make_price(stop_price)
            limit_price = self.instrument.make_price(take_profit_price)
        except ValueError:
            return
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=trigger_price,
                reduce_only=True,
            )
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                price=limit_price,
                reduce_only=True,
            )
        )
        self._exit_orders_placed = True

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.stc.reset()
        self._closes.clear()
        self._previous_close = None
        self._previous_stc = None
        self._previous_stc_up = None
        self._atr_stop = None
        self._atr_position = 0
        self._exit_orders_placed = False
        self._pending_exit_levels = None
        self._exit_pending = False
        self._deferred_entry = None
