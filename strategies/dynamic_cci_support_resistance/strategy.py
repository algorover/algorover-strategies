from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def cci_components(values: tuple[float, ...] | list[float]) -> tuple[float, float, float]:
    """Return CCI, simple average, and mean deviation for a complete window."""

    average = fmean(values)
    deviation = fmean(abs(value - average) for value in values)
    indicator = 0.0 if deviation <= 1e-12 else (values[-1] - average) / (0.015 * deviation)
    return indicator, average, deviation


def confirmed_pivot(
    values: tuple[float, ...] | list[float],
    left_bars: int,
    right_bars: int,
    find_high: bool,
) -> float | None:
    """Return the newly confirmed pivot value, or ``None`` when no pivot exists."""

    width = left_bars + right_bars + 1
    if len(values) < width:
        return None
    window = values[-width:]
    candidate = window[left_bars]
    extreme = max(window) if find_high else min(window)
    return candidate if candidate == extreme else None


def entry_signals(
    trend: int,
    trend_matter: bool,
    open_price: float,
    high_price: float,
    low_price: float,
    close_price: float,
    previous_high: float,
    previous_low: float,
    resistance: float | None,
    support: float | None,
) -> tuple[bool, bool]:
    """Return ``(buy, sell)`` using the source candle and trend conditions."""

    bullish = not trend_matter or trend == 1
    bearish = not trend_matter or trend == -1
    buy = (
        support is not None
        and bullish
        and min(previous_low, low_price) < support
        and close_price > open_price
        and close_price > support
    )
    sell = (
        resistance is not None
        and bearish
        and max(previous_high, high_price) > resistance
        and close_price < open_price
        and close_price < resistance
    )
    return buy, sell


def protective_levels(close_price: float, atr_value: float, ksl: float, ktp: float) -> tuple[float, float, float, float]:
    """Return long stop, long target, short stop, and short target."""

    return (
        close_price - atr_value * ksl,
        close_price + atr_value * ktp,
        close_price + atr_value * ksl,
        close_price - atr_value * ktp,
    )


STRATEGY_SLUG = "dynamic-cci-support-resistance"


class DynamicCciSupportResistanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 439639."""

    instrument_id: InstrumentId
    bar_type: BarType
    cci_length: PositiveInt = 50
    right_pivot: PositiveInt = 50
    left_pivot: PositiveInt = 50
    buffer: PositiveFloat = 10.0
    trend_matter: bool = True
    trend_type: str = "cross"
    slow_ma_length: PositiveInt = 100
    fast_ma_length: PositiveInt = 50
    slope_length: PositiveInt = 5
    atr_length: PositiveInt = 100
    stop_atr_multiple: PositiveFloat = 1.1
    target_atr_multiple: PositiveFloat = 2.2
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class DynamicCciSupportResistance(Strategy):
    """Bidirectional CCI pivot strategy migrated from FMZ 439639.

    Confirmed CCI pivots are forward-filled into price support and resistance.
    EMA cross or EMA slope supplies the optional trend direction. Protective
    distances use the larger of current ATR and the prior UTC day's maximum ATR.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An opposite signal closes the open position
    reduce-only first and opens the new side only in ``on_position_closed`` once the
    account is flat with no pending orders (the former single netting order sized
    position plus quantity is removed). The source ATR stop/target exits latch (cancel
    open orders, keep closing reduce-only) until flat with nothing pending; a position
    without stop levels (e.g. after a restart) is closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed order_quantity
    mapped to order_fraction), close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicCciSupportResistanceConfig) -> None:
        super().__init__(config)
        if config.trend_type not in {"cross", "slope"}:
            raise ValueError("trend_type must be 'cross' or 'slope'")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self.instrument: Instrument | None = None
        self._typical_prices: deque[float] = deque(maxlen=config.cci_length)
        pivot_width = config.left_pivot + config.right_pivot + 1
        self._cci_values: deque[float] = deque(maxlen=pivot_width)
        self._slow_ema_history: deque[float] = deque(maxlen=config.slope_length + 1)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_length)
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._trend_value = 0
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._upper_cci: float | None = None
        self._lower_cci: float | None = None
        self._day_key: int | None = None
        self._day_max_atr: float | None = None
        self._prior_day_max_atr: float | None = None
        self._long_stop: float | None = None
        self._long_target: float | None = None
        self._short_stop: float | None = None
        self._short_target: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._source_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        buy, sell, active_atr = state
        close = bar.close.as_double()
        levels = protective_levels(
            close,
            active_atr,
            self.config.stop_atr_multiple,
            self.config.target_atr_multiple,
        )

        if is_long:
            if sell:
                self._short_stop, self._short_target = levels[2], levels[3]
                self._reverse(OrderSide.SELL, close)
            return

        if is_short:
            if buy:
                self._long_stop, self._long_target = levels[0], levels[1]
                self._reverse(OrderSide.BUY, close)
            return

        if buy:
            self._long_stop, self._long_target = levels[0], levels[1]
            self._submit_entry(OrderSide.BUY, close)
        elif sell:
            self._short_stop, self._short_target = levels[2], levels[3]
            self._submit_entry(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, price)

    def _source_exit_hit(self, high_price: float, low_price: float, *, is_long: bool) -> bool:
        """Source ATR stop/target touch; missing levels fail closed."""
        if is_long:
            if self._long_stop is None or self._long_target is None:
                return True
            return low_price <= self._long_stop or high_price >= self._long_target
        if self._short_stop is None or self._short_target is None:
            return True
        return high_price >= self._short_stop or low_price <= self._short_target

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _advance(self, bar: Bar) -> tuple[bool, bool, float] | None:
        """Advance all indicators and return entry flags plus active ATR."""

        open_price = bar.open.as_double()
        high_price = bar.high.as_double()
        low_price = bar.low.as_double()
        close_price = bar.close.as_double()
        typical_price = (high_price + low_price + close_price) / 3.0

        self._update_emas(close_price)
        active_atr = self._update_atr(bar, high_price, low_price, close_price)
        self._typical_prices.append(typical_price)
        if len(self._typical_prices) < self.config.cci_length:
            self._remember_bar(high_price, low_price, close_price)
            return None

        current_cci, average, deviation = cci_components(tuple(self._typical_prices))
        self._cci_values.append(current_cci)
        upper = confirmed_pivot(
            tuple(self._cci_values),
            self.config.left_pivot,
            self.config.right_pivot,
            True,
        )
        lower = confirmed_pivot(
            tuple(self._cci_values),
            self.config.left_pivot,
            self.config.right_pivot,
            False,
        )
        if upper is not None:
            self._upper_cci = upper - self.config.buffer
        if lower is not None:
            self._lower_cci = lower + self.config.buffer
        resistance = None if self._upper_cci is None else self._upper_cci * 0.015 * deviation + average
        support = None if self._lower_cci is None else self._lower_cci * 0.015 * deviation + average

        trend = self._trend()
        previous_high = self._previous_high if self._previous_high is not None else high_price
        previous_low = self._previous_low if self._previous_low is not None else low_price
        signals = entry_signals(
            trend,
            self.config.trend_matter,
            open_price,
            high_price,
            low_price,
            close_price,
            previous_high,
            previous_low,
            resistance,
            support,
        )
        self._remember_bar(high_price, low_price, close_price)
        if active_atr is None:
            return None
        return signals[0], signals[1], active_atr

    def _update_emas(self, close_price: float) -> None:
        """Update Pine-style recursively seeded EMAs."""

        fast_alpha = 2.0 / (self.config.fast_ma_length + 1.0)
        slow_alpha = 2.0 / (self.config.slow_ma_length + 1.0)
        self._fast_ema = close_price if self._fast_ema is None else fast_alpha * close_price + (1.0 - fast_alpha) * self._fast_ema
        self._slow_ema = close_price if self._slow_ema is None else slow_alpha * close_price + (1.0 - slow_alpha) * self._slow_ema
        self._slow_ema_history.append(self._slow_ema)

    def _trend(self) -> int:
        if self._fast_ema is None or self._slow_ema is None:
            return self._trend_value
        if self.config.trend_type == "cross":
            if self._fast_ema > self._slow_ema:
                self._trend_value = 1
            elif self._fast_ema < self._slow_ema:
                self._trend_value = -1
            return self._trend_value
        if len(self._slow_ema_history) <= self.config.slope_length:
            return self._trend_value
        earlier = self._slow_ema_history[0]
        if self._slow_ema > earlier:
            self._trend_value = 1
        elif self._slow_ema < earlier:
            self._trend_value = -1
        return self._trend_value

    def _update_atr(
        self,
        bar: Bar,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> float | None:
        previous = self._previous_close
        true_range = high_price - low_price if previous is None else max(
            high_price - low_price,
            abs(high_price - previous),
            abs(low_price - previous),
        )
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.config.atr_length:
                self._atr = fmean(self._true_ranges)
        else:
            self._atr = (
                self._atr * (self.config.atr_length - 1) + true_range
            ) / self.config.atr_length
        if self._atr is None:
            return None

        # Nanosecond timestamps produce a stable UTC day bucket.
        day_key = int(bar.ts_event) // 86_400_000_000_000
        if self._day_key is None or day_key != self._day_key:
            self._prior_day_max_atr = self._day_max_atr
            self._day_max_atr = self._atr
            self._day_key = day_key
        else:
            self._day_max_atr = max(self._day_max_atr or self._atr, self._atr)
        return max(self._prior_day_max_atr or self._atr, self._atr)

    def _remember_bar(self, high_price: float, low_price: float, close_price: float) -> None:
        self._previous_high = high_price
        self._previous_low = low_price
        self._previous_close = close_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> bool:
        """Submit one managed-size market entry while flat."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._typical_prices.clear()
        self._cci_values.clear()
        self._slow_ema_history.clear()
        self._true_ranges.clear()
        self._fast_ema = None
        self._slow_ema = None
        self._trend_value = 0
        self._atr = None
        self._previous_close = None
        self._previous_high = None
        self._previous_low = None
        self._upper_cci = None
        self._lower_cci = None
        self._day_key = None
        self._day_max_atr = None
        self._prior_day_max_atr = None
        self._long_stop = None
        self._long_target = None
        self._short_stop = None
        self._short_target = None
        self._exit_pending = False
        self._deferred_entry = None
