from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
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


STRATEGY_SLUG = "dynamic-trend-filtered-atm-option-selling"


class ExponentialMovingAverage:
    """Track a Pine-compatible EMA after an SMA seed window."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("EMA period must be positive")
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class WilderRsi:
    """Track Pine RSI using Wilder averages seeded from a complete period."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("RSI period must be positive")
        self.period = period
        self.previous_close: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + self.average_gain / self.average_loss)


class DynamicTrendSignal:
    """Convert closes into the two source labels, both of which request a short entry."""

    def __init__(
        self,
        *,
        fast_ema_period: int,
        slow_ema_period: int,
        fast_sma_period: int,
        slow_sma_period: int,
        rsi_period: int,
        rsi_threshold: float,
    ) -> None:
        if fast_ema_period >= slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if fast_sma_period >= slow_sma_period:
            raise ValueError("fast_sma_period must be less than slow_sma_period")
        if not 0.0 < rsi_threshold < 100.0:
            raise ValueError("rsi_threshold must be between zero and one hundred")
        self.fast_ema = ExponentialMovingAverage(fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(slow_ema_period)
        self.fast_sma_period = fast_sma_period
        self.slow_sma_period = slow_sma_period
        self.closes: deque[float] = deque(maxlen=slow_sma_period)
        self.rsi = WilderRsi(rsi_period)
        self.rsi_threshold = rsi_threshold
        self.previous_fast_ema: float | None = None
        self.previous_slow_ema: float | None = None

    def update(self, close: float) -> str | None:
        """Return SELL_CALL, SELL_PUT, or None after processing one completed bar."""
        self.closes.append(close)
        fast_ema = self.fast_ema.update(close)
        slow_ema = self.slow_ema.update(close)
        rsi = self.rsi.update(close)
        crossed_under = False
        crossed_over = False
        if fast_ema is not None and slow_ema is not None:
            crossed_under = (
                self.previous_fast_ema is not None
                and self.previous_slow_ema is not None
                and fast_ema < slow_ema
                and self.previous_fast_ema >= self.previous_slow_ema
            )
            crossed_over = (
                self.previous_fast_ema is not None
                and self.previous_slow_ema is not None
                and fast_ema > slow_ema
                and self.previous_fast_ema <= self.previous_slow_ema
            )
            self.previous_fast_ema = fast_ema
            self.previous_slow_ema = slow_ema
        if (
            fast_ema is None
            or slow_ema is None
            or rsi is None
            or len(self.closes) < self.slow_sma_period
        ):
            return None
        fast_sma = sum(list(self.closes)[-self.fast_sma_period :]) / self.fast_sma_period
        slow_sma = sum(self.closes) / self.slow_sma_period
        if close < fast_sma and close < slow_sma and crossed_under and rsi < self.rsi_threshold:
            return "SELL_CALL"
        if close > fast_sma and close > slow_sma and crossed_over and rsi > self.rsi_threshold:
            return "SELL_PUT"
        return None


def is_market_close_exit(ts_event: int) -> bool:
    """Return whether a bar event occurs at the source's exact 15:24 clock time."""
    event_time = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
    return event_time.hour == 15 and event_time.minute == 24


def short_exit_reason(
    *,
    open_price: float,
    high: float,
    low: float,
    stop_price: float,
    target_price: float,
) -> str | None:
    """Return STOP or TARGET using Pine's assumed intrabar path when both are touched."""
    stop_touched = high >= stop_price
    target_touched = low <= target_price
    if stop_touched and target_touched:
        return "STOP" if abs(open_price - high) < abs(open_price - low) else "TARGET"
    if stop_touched:
        return "STOP"
    if target_touched:
        return "TARGET"
    return None


class DynamicTrendFilteredAtmOptionSellingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 489651 executable underlying-market strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 15
    fast_sma_period: PositiveInt = 50
    slow_sma_period: PositiveInt = 80
    rsi_period: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    stop_loss_ticks: PositiveInt = 5000
    take_profit_ticks: PositiveInt = 5000
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.69756563
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.84


class DynamicTrendFilteredAtmOptionSelling(Strategy):
    """Execute both FMZ option-labeled signals as short underlying-market entries.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, only while flat with no pending orders. Stop/target and
    clock exits latch (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; after a restart without levels they are rebuilt from the actual
    average entry price.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: DynamicTrendFilteredAtmOptionSellingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_ticks < 1 or config.take_profit_ticks < 1:
            raise ValueError("stop_loss_ticks and take_profit_ticks must be at least 1")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self.stop_price: float | None = None
        self.target_price: float | None = None
        self._exit_pending = False

    def _new_signal(self) -> DynamicTrendSignal:
        return DynamicTrendSignal(
            fast_ema_period=self.config.fast_ema_period,
            slow_ema_period=self.config.slow_ema_period,
            fast_sma_period=self.config.fast_sma_period,
            slow_sma_period=self.config.slow_sma_period,
            rsi_period=self.config.rsi_period,
            rsi_threshold=self.config.rsi_threshold,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self.signal.update(bar.close.as_double())
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_short or self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = is_short = False
        if in_position:
            entry = self._average_entry()
            if not is_short or entry is None:
                # Unexpected long, or a net position without a strategy position record.
                self._latch_exit(True)
                return
            if self.stop_price is None or self.target_price is None:
                self._set_levels(entry)
            if is_market_close_exit(bar.ts_event) or self._protective_exit_touched(bar):
                self._latch_exit(True)
                return
        elif not self._has_pending_orders():
            self.stop_price = None
            self.target_price = None
        if signal is not None and not in_position and not self._has_pending_orders():
            self._enter_short(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _set_levels(self, reference: float) -> None:
        tick_size = self.instrument.price_increment.as_double()
        self.stop_price = reference + self.config.stop_loss_ticks * tick_size
        self.target_price = reference - self.config.take_profit_ticks * tick_size

    def _protective_exit_touched(self, bar: Bar) -> bool:
        if self.stop_price is None or self.target_price is None:
            return False
        return short_exit_reason(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            stop_price=self.stop_price,
            target_price=self.target_price,
        ) is not None

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_short(self, close: float) -> None:
        quantity = self._quantity(close)
        if quantity is None:
            return
        self._set_levels(close)
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.stop_price = None
        self.target_price = None
        self._exit_pending = False
