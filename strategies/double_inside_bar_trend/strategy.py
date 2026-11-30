from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor, isqrt
from typing import Sequence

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


STRATEGY_SLUG = "double-inside-bar-trend"


def double_inside_bar(highs: Sequence[float], lows: Sequence[float]) -> bool:
    """Return whether the last two bars are both inside the preceding mother bar."""
    if len(highs) < 3 or len(lows) < 3:
        return False
    return (
        highs[-3] > highs[-2]
        and highs[-3] > highs[-1]
        and lows[-3] < lows[-2]
        and lows[-3] < lows[-1]
    )


def hull_moving_average(values: Sequence[float], length: int) -> float | None:
    """Return the latest Pine-compatible HMA value, or None during warm-up."""
    if length < 1:
        raise ValueError("length must be positive")
    half_length = max(1, length // 2)
    root_length = max(1, isqrt(length))
    required = length + root_length - 1
    if len(values) < required:
        return None

    def weighted_average(window: Sequence[float]) -> float:
        denominator = len(window) * (len(window) + 1) / 2
        return sum((index + 1) * value for index, value in enumerate(window)) / denominator

    transformed: list[float] = []
    for end in range(len(values) - root_length + 1, len(values) + 1):
        long_value = weighted_average(values[end - length : end])
        short_value = weighted_average(values[end - half_length : end])
        transformed.append(2.0 * short_value - long_value)
    return weighted_average(transformed)


class DoubleInsideBarTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 45
    atr_length: PositiveInt = 50
    atr_factor: PositiveFloat = 2.5
    take_profit_ratio: PositiveFloat = 2.0
    stop_loss_type: str = "ATR"
    fixed_stop_loss_pips: PositiveFloat = 10.0
    fixed_take_profit_pips: PositiveFloat = 20.0
    use_risk_management: bool = True
    risk_percent: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DoubleInsideBarTrend(Strategy):
    """Trade double-inside-bar breakouts in the direction of the HMA trend.

    The source places stop entries at the latest inside bar extreme. This bar-based
    port retains that pending trigger and submits a market order only after a later
    bar crosses it. Exit distances are frozen when the signal is created.

    Strategy Refactor V3: entries go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot. ``initial_capital x leverage x
    order_fraction`` is the maximum entry notional; with ``use_risk_management`` the
    source risk sizing (``risk_percent`` of capital lost at the stop distance) is kept
    as a bounded ``strategy_size_multiplier`` in (0, 1] against that budget, using
    ``initial_capital`` instead of the live account balance. The source stop-loss /
    take-profit exit is kept; a triggered exit latches (cancel open orders, keep
    closing reduce-only) until flat with nothing pending.
    """

    def __init__(self, config: DoubleInsideBarTrendConfig) -> None:
        super().__init__(config)
        if config.stop_loss_type not in ("ATR", "FIX"):
            raise ValueError("stop_loss_type must be ATR or FIX")
        if config.risk_percent > 100.0:
            raise ValueError("risk_percent must be <= 100")
        if config.atr_factor < 0.01 or config.fixed_stop_loss_pips < 0.1:
            raise ValueError("stop distances must be at least atr_factor 0.01 / 0.1 pips")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = int(config.ma_length) + isqrt(int(config.ma_length))
        self._closes: deque[float] = deque(maxlen=history_size)
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._atr_seed: list[float] = []
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._pending_side: OrderSide | None = None
        self._pending_trigger = 0.0
        self._pending_stop_ticks = 0
        self._pending_take_profit_ticks = 0
        self._entry_submitted = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        hma = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if is_long or is_short:
            self._entry_submitted = False
            self._pending_side = None
            self._manage_exit(bar, is_long)
            return

        if self._entry_submitted:
            return
        if self._pending_side is not None and self._pending_crossed(bar):
            self._submit_pending_entry(bar)
            return

        if hma is None or self._atr is None:
            return
        if not double_inside_bar(self._highs, self._lows):
            return

        close = bar.close.as_double()
        if close > hma:
            self._set_pending(OrderSide.BUY, bar.high.as_double())
        elif close < hma:
            self._set_pending(OrderSide.SELL, bar.low.as_double())

    def _advance(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self._update_atr(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        return hull_moving_average(tuple(self._closes), int(self.config.ma_length))

    def _update_atr(self, true_range: float) -> None:
        length = int(self.config.atr_length)
        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == length:
                self._atr = sum(self._atr_seed) / length
            return
        self._atr = (self._atr * (length - 1) + true_range) / length

    def _set_pending(self, side: OrderSide, trigger: float) -> None:
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        if self.config.stop_loss_type == "ATR":
            assert self._atr is not None
            stop_ticks = floor(self._atr * float(self.config.atr_factor) / tick_size + 0.5)
            take_profit_ticks = floor(stop_ticks * float(self.config.take_profit_ratio) + 0.5)
        else:
            stop_ticks = floor(float(self.config.fixed_stop_loss_pips) * 10.0 + 0.5)
            take_profit_ticks = floor(float(self.config.fixed_take_profit_pips) * 10.0 + 0.5)
        if stop_ticks <= 0 or take_profit_ticks <= 0:
            return
        self._pending_side = side
        self._pending_trigger = trigger
        self._pending_stop_ticks = stop_ticks
        self._pending_take_profit_ticks = take_profit_ticks

    def _pending_crossed(self, bar: Bar) -> bool:
        if self._pending_side == OrderSide.BUY:
            return bar.high.as_double() >= self._pending_trigger
        return bar.low.as_double() <= self._pending_trigger

    def _submit_pending_entry(self, bar: Bar) -> None:
        assert self.instrument is not None
        assert self._pending_side is not None
        side = self._pending_side
        open_price = bar.open.as_double()
        if side == OrderSide.BUY:
            expected_fill = max(open_price, self._pending_trigger)
        else:
            expected_fill = min(open_price, self._pending_trigger)
        quantity = self._quantity(
            expected_fill,
            strategy_size_multiplier=self._risk_size_multiplier(expected_fill),
        )
        if quantity is None:
            return

        tick_size = self.instrument.price_increment.as_double()
        stop_distance = self._pending_stop_ticks * tick_size
        take_profit_distance = self._pending_take_profit_ticks * tick_size
        if side == OrderSide.BUY:
            self._stop_price = expected_fill - stop_distance
            self._take_profit_price = expected_fill + take_profit_distance
        else:
            self._stop_price = expected_fill + stop_distance
            self._take_profit_price = expected_fill - take_profit_distance
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_submitted = True
        self._pending_side = None

    def _risk_size_multiplier(self, entry_price: float) -> float:
        """Map the source fixed-risk sizing to a multiplier bounded by the order budget.

        ``risk_percent`` of initial capital is lost at the frozen stop distance; the
        resulting notional is expressed relative to ``initial_capital x leverage x
        order_fraction`` and capped at 1 so the managed budget stays the maximum.
        """
        if not self.config.use_risk_management:
            return 1.0
        assert self.instrument is not None
        stop_distance = self._pending_stop_ticks * self.instrument.price_increment.as_double()
        if stop_distance <= 0.0 or entry_price <= 0.0:
            return 1.0
        risk_notional_fraction = float(self.config.risk_percent) / 100.0 * entry_price / stop_distance
        budget_fraction = float(self.config.leverage) * float(self.config.order_fraction)
        return min(1.0, risk_notional_fraction / budget_fraction)

    def _quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                     "strategy_size_multiplier": strategy_size_multiplier,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _manage_exit(self, bar: Bar, is_long: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            should_exit = low <= self._stop_price or high >= self._take_profit_price
        else:
            should_exit = high >= self._stop_price or low <= self._take_profit_price
        if should_exit:
            self._stop_price = 0.0
            self._take_profit_price = 0.0
            self._latch_exit(True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._atr_seed.clear()
        self._atr = None
        self._previous_close = None
        self._pending_side = None
        self._pending_trigger = 0.0
        self._pending_stop_ticks = 0
        self._pending_take_profit_ticks = 0
        self._entry_submitted = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
