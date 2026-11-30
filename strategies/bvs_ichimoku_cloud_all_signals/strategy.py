from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SignalChoice = Literal[
    "Tenkan/Kijun",
    "Tenkan/Kijun+Kumo",
    "Price/Tenkan",
    "Price/Tenkan+Kumo",
    "Price/Kijun",
    "Price/Kijun+Kumo",
    "Price/Kumo",
    "Kumo Color",
]


class BvsIchimokuCloudAllSignalsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the FMZ PineScript inputs and hourly source bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    signal_choice: SignalChoice = "Tenkan/Kijun"
    jpy_pair: bool = False
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    lagging_span2_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_multiplier: PositiveFloat = 1.5
    take_profit_multiplier: PositiveFloat = 1.0
    year_of_testing: PositiveInt = 3
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class _IchimokuState:
    """Maintain Pine-compatible Donchian midpoints and displaced cloud values."""

    def __init__(
        self,
        conversion_periods: int,
        base_periods: int,
        lagging_span2_periods: int,
        displacement: int,
    ) -> None:
        self.conversion_periods = conversion_periods
        self.base_periods = base_periods
        self.lagging_span2_periods = lagging_span2_periods
        self.displacement = displacement
        capacity = lagging_span2_periods + displacement + 2
        self.highs: deque[float] = deque(maxlen=capacity)
        self.lows: deque[float] = deque(maxlen=capacity)
        self.lead_a: deque[float] = deque(maxlen=displacement + 1)
        self.lead_b: deque[float] = deque(maxlen=displacement + 1)

    @staticmethod
    def _donchian(values_high: list[float], values_low: list[float], period: int) -> float:
        """Return the midpoint of the trailing highest high and lowest low."""
        return (max(values_high[-period:]) + min(values_low[-period:])) / 2.0

    def update(self, high: float, low: float) -> tuple[float, float, float | None, float | None]:
        """Return conversion, base, displaced cloud high, and displaced cloud low."""
        self.highs.append(high)
        self.lows.append(low)
        highs = list(self.highs)
        lows = list(self.lows)
        conversion = self._donchian(highs, lows, min(len(highs), self.conversion_periods))
        base = self._donchian(highs, lows, min(len(highs), self.base_periods))
        span_b = self._donchian(highs, lows, min(len(highs), self.lagging_span2_periods))
        self.lead_a.append((conversion + base) / 2.0)
        self.lead_b.append(span_b)
        if not self.initialized:
            return conversion, base, None, None
        displaced_a = self.lead_a[0]
        displaced_b = self.lead_b[0]
        return conversion, base, max(displaced_a, displaced_b), min(displaced_a, displaced_b)

    @property
    def initialized(self) -> bool:
        required = self.lagging_span2_periods + self.displacement - 1
        return len(self.highs) >= required and len(self.lead_a) >= self.displacement

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.lead_a.clear()
        self.lead_b.clear()


class _AtrState:
    """Compute Pine ATR as Wilder's moving average seeded by a true-range SMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.previous_close: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self.previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if not self.initialized:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) == self.period:
                self.value = sum(self.true_ranges) / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + true_range) / self.period

    def reset(self) -> None:
        self.true_ranges.clear()
        self.previous_close = None
        self.value = 0.0
        self.initialized = False


def _crossed_over(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return previous_left <= previous_right and left > right


def _crossed_under(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    return previous_left >= previous_right and left < right


def _signal_direction(
    choice: SignalChoice,
    previous: tuple[float, float, float, float, float, float],
    current: tuple[float, float, float, float, float, float],
) -> OrderSide | None:
    """Return the Pine continuation direction from close, lines, and cloud values."""
    prev_close, prev_conversion, prev_base, prev_high, prev_low, prev_span_delta = previous
    close, conversion, base, cloud_high, cloud_low, span_delta = current
    long_signal = False
    short_signal = False
    if choice in ("Tenkan/Kijun", "Tenkan/Kijun+Kumo"):
        long_signal = _crossed_over(prev_conversion, prev_base, conversion, base)
        short_signal = _crossed_under(prev_conversion, prev_base, conversion, base)
    elif choice in ("Price/Tenkan", "Price/Tenkan+Kumo"):
        long_signal = _crossed_over(prev_close, prev_conversion, close, conversion)
        short_signal = _crossed_under(prev_close, prev_conversion, close, conversion)
    elif choice in ("Price/Kijun", "Price/Kijun+Kumo"):
        long_signal = _crossed_over(prev_close, prev_base, close, base)
        short_signal = _crossed_under(prev_close, prev_base, close, base)
    elif choice == "Price/Kumo":
        long_signal = _crossed_over(prev_close, prev_high, close, cloud_high)
        short_signal = _crossed_under(prev_close, prev_low, close, cloud_low)
    elif choice == "Kumo Color":
        long_signal = _crossed_over(prev_span_delta, 0.0, span_delta, 0.0)
        short_signal = _crossed_under(prev_span_delta, 0.0, span_delta, 0.0)

    if choice.endswith("+Kumo"):
        long_signal = long_signal and close > cloud_high
        short_signal = short_signal and close < cloud_low
    if long_signal:
        return OrderSide.BUY
    if short_signal:
        return OrderSide.SELL
    return None


def _exit_side_from_bar(
    is_long: bool,
    open_price: float,
    high: float,
    low: float,
    stop_price: float,
    take_profit_price: float,
) -> OrderSide | None:
    """Return an exit side using TradingView's deterministic intrabar path assumption."""
    stop_touched = low <= stop_price if is_long else high >= stop_price
    profit_touched = high >= take_profit_price if is_long else low <= take_profit_price
    if not stop_touched and not profit_touched:
        return None
    if stop_touched and profit_touched:
        high_first = abs(open_price - high) < abs(open_price - low)
        stop_first = not high_first if is_long else high_first
        if stop_first:
            return OrderSide.SELL if is_long else OrderSide.BUY
    return OrderSide.SELL if is_long else OrderSide.BUY


class BvsIchimokuCloudAllSignals(Strategy):
    """Hourly Ichimoku cross strategy with Pine-compatible ATR tick exits."""

    def __init__(self, config: BvsIchimokuCloudAllSignalsConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.ichimoku = _IchimokuState(
            config.conversion_periods,
            config.base_periods,
            config.lagging_span2_periods,
            config.displacement,
        )
        self.atr = _AtrState(14)
        self.previous_signal_values: tuple[float, float, float, float, float, float] | None = None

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
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type == self.config.bar_type:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        conversion, base, cloud_high, cloud_low = self.ichimoku.update(high, low)
        self.atr.update(high, low, close)
        if cloud_high is None or cloud_low is None or not self.atr.initialized:
            return
        span_delta = self.ichimoku.lead_a[0] - self.ichimoku.lead_b[0]
        current = (close, conversion, base, cloud_high, cloud_low, span_delta)
        previous = self.previous_signal_values
        self.previous_signal_values = current
        if previous is None or not allow_orders or self.instrument is None:
            return
        bar_year = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).year
        if bar_year <= 2020 - self.config.year_of_testing:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions and self._exit_touched(positions[0], open_price, high, low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        direction = _signal_direction(self.config.signal_choice, previous, current)
        if direction is None:
            return
        if positions:
            position_is_long = positions[0].is_long
            if (direction == OrderSide.BUY) == position_is_long:
                return
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(direction)

    def _exit_touched(self, position, open_price: float, high: float, low: float) -> bool:
        assert self.instrument is not None
        entry_price = float(position.avg_px_open)
        pip_adjuster = 1000.0 if self.config.jpy_pair else 100000.0
        tick_size = self.instrument.price_increment.as_double()
        stop_distance = self.atr.value * pip_adjuster * self.config.stop_loss_multiplier * tick_size
        profit_distance = self.atr.value * pip_adjuster * self.config.take_profit_multiplier * tick_size
        if position.is_long:
            stop_price = entry_price - stop_distance
            take_profit_price = entry_price + profit_distance
        else:
            stop_price = entry_price + stop_distance
            take_profit_price = entry_price - profit_distance
        return _exit_side_from_bar(
            position.is_long,
            open_price,
            high,
            low,
            stop_price,
            take_profit_price,
        ) is not None

    def _submit_entry(self, side: OrderSide) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float):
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
                strategy_slug="bvs-ichimoku-cloud-all-signals", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bvs-ichimoku-cloud-all-signals", instrument_id=str(self.config.instrument_id),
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

    def on_reset(self) -> None:
        self.ichimoku.reset()
        self.atr.reset()
        self.previous_signal_values = None

        return True
