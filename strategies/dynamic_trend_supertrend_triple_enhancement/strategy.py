from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "dynamic-trend-supertrend-triple-enhancement"
MIN_STOP_POINTS = 0.01


class WilderAverage:
    """Calculate Pine-style RMA using an SMA seed."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Return the updated average, or None until the seed is complete."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.length:
                return None
            self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineSupertrend:
    """Reproduce Pine SuperTrend direction signs and band persistence."""

    def __init__(self, factor: float, atr_period: int) -> None:
        if factor <= 0.0:
            raise ValueError("SuperTrend factor must be positive")
        self.factor = factor
        self.atr = WilderAverage(atr_period)
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.previous_direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        """Return 1 for downtrend, -1 for uptrend, or None during warm-up."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        atr = self.atr.update(true_range)
        if atr is None:
            self.previous_close = close
            return None

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        if self.previous_upper is not None and self.previous_lower is not None:
            if not (upper < self.previous_upper or self.previous_close > self.previous_upper):
                upper = self.previous_upper
            if not (lower > self.previous_lower or self.previous_close < self.previous_lower):
                lower = self.previous_lower

        if self.previous_direction is None:
            direction = 1
        elif self.previous_direction == 1:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1

        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        self.previous_direction = direction
        return direction


class PineEma:
    """Calculate the recursive EMA used for the source close-price filter."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("EMA length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, close: float) -> float:
        """Return the EMA after including the current close."""
        self.value = close if self.value is None else self.alpha * close + (1.0 - self.alpha) * self.value
        return self.value


def entry_signal(
    previous_direction: int | None,
    direction: int | None,
    close: float,
    ema: float,
) -> str | None:
    """Return the source entry side for a confirmed SuperTrend direction change."""
    if previous_direction == 1 and direction == -1 and close > ema:
        return "LONG"
    if previous_direction == -1 and direction == 1 and close < ema:
        return "SHORT"
    return None


class CloseBasedStops:
    """Track the source fixed and trailing stops using bar closes only."""

    def __init__(self, initial_points: float, trailing_points: float) -> None:
        if initial_points <= 0.0 or trailing_points <= 0.0:
            raise ValueError("Stop distances must be positive")
        self.initial_points = initial_points
        self.trailing_points = trailing_points
        self.side: str | None = None
        self.entry_price: float | None = None
        self.initial_stop: float | None = None
        self.trailing_stop: float | None = None

    def open(self, side: str, entry_price: float) -> None:
        """Record the signal close exactly as the source entry reference."""
        if side not in {"LONG", "SHORT"}:
            raise ValueError("Stop side must be LONG or SHORT")
        self.side = side
        self.entry_price = entry_price
        offset = -self.initial_points if side == "LONG" else self.initial_points
        self.initial_stop = entry_price + offset
        self.trailing_stop = None

    def clear(self) -> None:
        self.side = None
        self.entry_price = None
        self.initial_stop = None
        self.trailing_stop = None

    def update(self, close: float) -> str | None:
        """Return INITIAL, TRAILING, or None after processing one close."""
        if self.side is None or self.entry_price is None or self.initial_stop is None:
            return None
        if self.side == "LONG":
            if close <= self.initial_stop:
                return "INITIAL"
            if close - self.entry_price >= self.trailing_points:
                candidate = close - self.trailing_points
                self.trailing_stop = candidate if self.trailing_stop is None else max(self.trailing_stop, candidate)
            if self.trailing_stop is not None and close < self.trailing_stop:
                return "TRAILING"
            return None

        if close >= self.initial_stop:
            return "INITIAL"
        if self.entry_price - close >= self.trailing_points:
            candidate = close + self.trailing_points
            self.trailing_stop = candidate if self.trailing_stop is None else min(self.trailing_stop, candidate)
        if self.trailing_stop is not None and close > self.trailing_stop:
            return "TRAILING"
        return None


class DynamicTrendSupertrendTripleEnhancementStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """FMZ 478694 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 16
    factor: PositiveFloat = 3.02
    ma_period: PositiveInt = 49
    trail_points: PositiveFloat = 70.0
    initial_stop_loss_points: PositiveFloat = 50.0
    warmup_days: PositiveInt = 60
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0372035
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0447


class DynamicTrendSupertrendTripleEnhancementStrategy(Strategy):
    """Daily SuperTrend reversal strategy migrated faithfully from FMZ 478694.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, only while flat with no pending orders. Initial and trailing
    stop exits latch (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; after a restart without stop state, stops are rebuilt from the
    actual average entry price. Shutdown cancels orders and closes reduce-only.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop rebuild, exit latch
    and shutdown close.
    """

    def __init__(self, config: DynamicTrendSupertrendTripleEnhancementStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if (
            config.initial_stop_loss_points < MIN_STOP_POINTS
            or config.trail_points < MIN_STOP_POINTS
        ):
            raise ValueError("initial_stop_loss_points and trail_points must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend = PineSupertrend(config.factor, config.atr_period)
        self.ema = PineEma(config.ma_period)
        self.stops = CloseBasedStops(config.initial_stop_loss_points, config.trail_points)
        self.previous_direction: int | None = None
        self._exit_pending = False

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
        direction = self.supertrend.update(high, low, close)
        ema = self.ema.update(close)
        signal = entry_signal(self.previous_direction, direction, close, ema)
        if direction is not None:
            self.previous_direction = direction
        if not allow_orders:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending_orders():
            return

        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold.
                self._latch_exit(True)
                return
            if self.stops.side is None:
                # Restart without stop state: rebuild from the actual average entry.
                self.stops.open("LONG" if is_long else "SHORT", entry)
            stop_reason = self.stops.update(close)
            if stop_reason is not None:
                self._latch_exit(True)
            return

        self.stops.clear()
        if signal is not None:
            self._enter(signal, close)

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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, signal_close: float) -> None:
        """Submit one managed market entry only while the net position is flat."""
        quantity = self._quantity(signal_close)
        if quantity is None:
            return
        self.stops.open(signal, signal_close)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if signal == "LONG" else OrderSide.SELL,
                quantity=quantity,
            )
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.supertrend = PineSupertrend(self.config.factor, self.config.atr_period)
        self.ema = PineEma(self.config.ma_period)
        self.stops.clear()
        self.previous_direction = None
        self._exit_pending = False
