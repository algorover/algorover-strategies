from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


DAY_NS = 86_400_000_000_000
ORDER_TYPES = frozenset({"Longs+Shorts", "LongsOnly", "ShortsOnly"})


class PineSupertrendState:
    """Reproduce the FMZ Pine v4 Supertrend function bar by bar."""

    def __init__(self, period: int, factor: float) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.trend_up: float | None = None
        self.trend_down: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update the Pine state and return its line, or None during ATR warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        previous_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        up = middle - self.factor * self.atr
        down = middle + self.factor * self.atr
        if self.trend_up is None or self.trend_down is None or previous_close is None:
            self.trend_up = up
            self.trend_down = down
            self.trend = 1
        else:
            previous_up = self.trend_up
            previous_down = self.trend_down
            self.trend_up = max(up, previous_up) if previous_close > previous_up else up
            self.trend_down = min(down, previous_down) if previous_close < previous_down else down
            if close > previous_down:
                self.trend = 1
            elif close < previous_up:
                self.trend = -1
        return self.trend_up if self.trend == 1 else self.trend_down

    def reset(self) -> None:
        """Clear all rolling values while preserving the configured parameters."""
        self.__init__(self.period, self.factor)


class DailySupertrendFromBars:
    """Aggregate source bars into UTC days and expose the prior completed daily line."""

    def __init__(self, period: int, factor: float) -> None:
        self.indicator = PineSupertrendState(period, factor)
        self.day: int | None = None
        self.high: float | None = None
        self.low: float | None = None
        self.close: float | None = None
        self.active_line: float | None = None

    def update(self, ts_event: int, high: float, low: float, close: float) -> float | None:
        """Return the prior completed daily line used by Pine security on this bar."""
        # The one-nanosecond shift assigns a bar ending at midnight to the day it closes.
        bar_day = (ts_event - 1) // DAY_NS
        if self.day is not None and bar_day != self.day:
            assert self.high is not None
            assert self.low is not None
            assert self.close is not None
            self.active_line = self.indicator.update(self.high, self.low, self.close)
            self.high = high
            self.low = low
        elif self.day is None:
            self.high = high
            self.low = low
        else:
            assert self.high is not None
            assert self.low is not None
            self.high = max(self.high, high)
            self.low = min(self.low, low)
        self.day = bar_day
        self.close = close
        return self.active_line

    def reset(self) -> None:
        """Clear the daily aggregate and its Supertrend state."""
        self.__init__(self.indicator.period, self.indicator.factor)


class SmaCrossState:
    """Track Pine SMA cross events and the barssince-derived trade regime."""

    def __init__(self, fast_length: int, slow_length: int) -> None:
        if fast_length <= 0 or slow_length <= 0:
            raise ValueError("SMA lengths must be positive")
        self.fast_values: deque[float] = deque(maxlen=fast_length)
        self.slow_values: deque[float] = deque(maxlen=slow_length)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.seen_crossover = False
        self.seen_crossunder = False
        self.regime: str | None = None

    def update(self, close: float) -> tuple[str | None, bool, bool]:
        """Return `(regime, crossover, crossunder)` after consuming one close."""
        self.fast_values.append(close)
        self.slow_values.append(close)
        if len(self.fast_values) < self.fast_values.maxlen or len(self.slow_values) < self.slow_values.maxlen:
            return None, False, False
        fast = sum(self.fast_values) / len(self.fast_values)
        slow = sum(self.slow_values) / len(self.slow_values)
        crossover = False
        crossunder = False
        if self.previous_fast is not None and self.previous_slow is not None:
            crossover = self.previous_fast <= self.previous_slow and fast > slow
            crossunder = self.previous_fast >= self.previous_slow and fast < slow
        self.previous_fast = fast
        self.previous_slow = slow
        if crossover:
            self.seen_crossover = True
            if self.seen_crossunder:
                self.regime = "LONG"
        elif crossunder:
            self.seen_crossunder = True
            if self.seen_crossover:
                self.regime = "SHORT"
        return self.regime, crossover, crossunder

    def reset(self) -> None:
        """Clear all SMA and cross history while preserving window lengths."""
        self.__init__(self.fast_values.maxlen, self.slow_values.maxlen)


def entry_signal(
    close: float,
    supertrend_line: float | None,
    regime: str | None,
    order_type: str,
) -> str | None:
    """Return the FMZ entry side after direction and order-mode checks."""
    if supertrend_line is None:
        return None
    if regime == "LONG" and order_type != "ShortsOnly" and close >= supertrend_line:
        return "LONG"
    if regime == "SHORT" and order_type != "LongsOnly" and close <= supertrend_line:
        return "SHORT"
    return None


class BestSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 426249 configuration using its original numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 7
    slow_length: PositiveInt = 20
    supertrend_factor: PositiveFloat = 3.0
    supertrend_period: PositiveInt = 3
    max_total_exposure_fraction: PositiveFloat = 0.1
    warmup_days: PositiveInt = 7
    trade_start_ns: PositiveInt = 1
    order_type: str = "Longs+Shorts"


class BestSupertrendStrategy(Strategy):
    """Faithful FMZ 426249 migration on source bars with prior-day Supertrend."""

    def __init__(self, config: BestSupertrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_type not in ORDER_TYPES:
            raise ValueError(f"Unsupported order type: {config.order_type}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend = DailySupertrendFromBars(
            config.supertrend_period,
            config.supertrend_factor,
        )
        self.sma = SmaCrossState(config.fast_length, config.slow_length)
        self._pending_reversal: str | None = None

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
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        supertrend_line = self.supertrend.update(bar.ts_event, high, low, close)
        regime, crossover, crossunder = self.sma.update(close)
        if not allow_orders or self._has_pending_orders():
            return
        if self._pending_reversal is not None:
            if self.portfolio.is_flat(self.config.instrument_id):
                pending_signal = self._pending_reversal
                self._pending_reversal = None
                self._submit_entry(pending_signal, close)
            return
        signal = entry_signal(close, supertrend_line, regime, self.config.order_type)
        if signal is not None:
            self._enter(signal, close)
        else:
            self._hard_exit(crossover=crossover, crossunder=crossunder)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, price: float) -> None:
        """Ignore same-side signals and complete reversals only after a flat fill."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        reversing = (signal == "LONG" and is_short) or (signal == "SHORT" and is_long)
        if reversing:
            self._pending_reversal = signal
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(signal, price)

    def _submit_entry(self, signal: str, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
                quantity=quantity,
            )
        )

    def _position_quantity(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="best-supertrend-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="best-supertrend-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _hard_exit(self, *, crossover: bool, crossunder: bool) -> None:
        """Close only the side invalidated by the original fast/slow SMA cross."""
        if crossunder and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif crossover and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.supertrend.reset()
        self.sma.reset()
        self._pending_reversal = None
