from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _Signal:
    enter_long: bool
    enter_short: bool
    close_long: bool
    close_short: bool


class _CciAtrLine:
    """Calculate the source CCI-directed, WMA-TR ratcheting line."""

    def __init__(self, cci_period: int, atr_period: int, multiplier: float) -> None:
        self.cci_period = cci_period
        self.atr_period = atr_period
        self.multiplier = multiplier
        self._closes: deque[float] = deque(maxlen=cci_period)
        self._true_ranges: deque[float] = deque(maxlen=atr_period)
        self._previous_close: float | None = None
        self._previous_cci: float | None = None
        self._previous_buffer_up: float | None = None
        self._previous_buffer_down: float | None = None
        self._previous_line: float | None = None
        self.swap = 0

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        self._true_ranges.append(true_range)
        self._closes.append(close)
        if len(self._true_ranges) < self.atr_period or len(self._closes) < self.cci_period:
            return None

        weighted_total = sum(
            weight * value for weight, value in enumerate(self._true_ranges, start=1)
        )
        weight_sum = self.atr_period * (self.atr_period + 1) / 2.0
        weighted_true_range = weighted_total / weight_sum

        closes = list(self._closes)
        mean = sum(closes) / len(closes)
        mean_deviation = sum(abs(value - mean) for value in closes) / len(closes)
        cci = (close - mean) / (0.015 * mean_deviation) if mean_deviation else 0.0

        buffer_down = high + self.multiplier * weighted_true_range
        buffer_up = low - self.multiplier * weighted_true_range
        previous_cci = self._previous_cci
        if previous_cci is not None:
            if cci >= 0.0 and previous_cci < 0.0 and self._previous_buffer_down is not None:
                buffer_up = self._previous_buffer_down
            if cci <= 0.0 and previous_cci > 0.0 and self._previous_buffer_up is not None:
                buffer_down = self._previous_buffer_up

        if cci >= 0.0 and self._previous_buffer_up is not None:
            buffer_up = max(buffer_up, self._previous_buffer_up)
        elif cci <= 0.0 and self._previous_buffer_down is not None:
            buffer_down = min(buffer_down, self._previous_buffer_down)

        line = buffer_up if cci >= 0.0 else buffer_down
        if self._previous_line is not None:
            if line > self._previous_line:
                self.swap = 1
            elif line < self._previous_line:
                self.swap = -1

        self._previous_cci = cci
        self._previous_buffer_up = buffer_up
        self._previous_buffer_down = buffer_down
        self._previous_line = line
        return self.swap

    def reset(self) -> None:
        self.__init__(self.cci_period, self.atr_period, self.multiplier)


class _ThreeHourSignals:
    """Rebuild source three-hour chart bars from its one-hour confirmation feed."""

    def __init__(self, cci_period: int, atr_period: int, multiplier: float) -> None:
        self._chart = _CciAtrLine(cci_period, atr_period, multiplier)
        self._confirmation = _CciAtrLine(cci_period, atr_period, multiplier)
        self._parts: list[tuple[float, float, float, float]] = []
        self._previous_chart_swap: int | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> _Signal | None:
        previous_confirmation = self._confirmation.swap
        self._confirmation.update(high, low, close)
        self._parts.append((open_, high, low, close))
        if len(self._parts) < 3:
            return None

        chart_open = self._parts[0][0]
        chart_high = max(part[1] for part in self._parts)
        chart_low = min(part[2] for part in self._parts)
        chart_close = self._parts[-1][3]
        self._parts.clear()
        chart_swap = self._chart.update(chart_high, chart_low, chart_close)
        if chart_swap is None:
            return None
        previous_chart = self._previous_chart_swap
        self._previous_chart_swap = chart_swap
        if previous_chart is None:
            return None

        turned_green = previous_chart == -1 and chart_swap == 1
        turned_red = previous_chart == 1 and chart_swap == -1
        return _Signal(
            enter_long=turned_green and previous_confirmation == 1,
            enter_short=turned_red and previous_confirmation == -1,
            close_long=turned_red,
            close_short=turned_green,
        )

    def reset(self) -> None:
        self._chart.reset()
        self._confirmation.reset()
        self._parts.clear()
        self._previous_chart_swap = None


class CciAtrTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    take_profit_pct: float = 1.4
    stop_loss_pct: float = 0.7
    cci_period: PositiveInt = 10
    atr_period: PositiveInt = 2
    atr_multiplier: PositiveFloat = 1.0
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class CciAtrTrendFollowing(Strategy):
    """FMZ 427890 CCI and ATR trend follower with one-hour confirmation.

    The source runs its chart logic on three-hour bars and samples a one-hour
    version with a one-bar lag. The configured one-hour feed reconstructs both
    timeframes without look-ahead. Percentage exits retain the source levels.
    """

    def __init__(self, config: CciAtrTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.take_profit_pct < 0.0 or config.stop_loss_pct < 0.0:
            raise ValueError("Exit percentages must be non-negative")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _ThreeHourSignals(
            int(config.cci_period),
            int(config.atr_period),
            float(config.atr_multiplier),
        )
        self._entry_price: float | None = None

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> _Signal | None:
        signal = self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not trade:
            return signal
        if self._has_pending():
            return signal

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_reached(bar, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None
            return signal
        if signal is None:
            return None

        if signal.close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._entry_price = None
        if signal.close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._entry_price = None

        close_price = bar.close.as_double()
        if signal.enter_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close_price)
        elif signal.enter_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close_price)
        return signal

    def _exit_reached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._entry_price is None:
            return False
        take_profit = float(self.config.take_profit_pct) * 0.01
        stop_loss = float(self.config.stop_loss_pct) * 0.01
        if is_long:
            return (
                bar.high.as_double() >= self._entry_price * (1.0 + take_profit)
                or bar.low.as_double() <= self._entry_price * (1.0 - stop_loss)
            )
        if is_short:
            return (
                bar.low.as_double() <= self._entry_price * (1.0 - take_profit)
                or bar.high.as_double() >= self._entry_price * (1.0 + stop_loss)
            )
        return False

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
        self._entry_price = price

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
                strategy_slug="cci-atr-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cci-atr-trend-following", instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._entry_price = None

        return True
