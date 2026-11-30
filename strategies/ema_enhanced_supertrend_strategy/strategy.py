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


STRATEGY_SLUG = "ema-enhanced-supertrend-strategy"


class PineAtrState:
    """Calculate Pine true range with either Wilder RMA or rolling SMA."""

    def __init__(self, period: int, use_wilder: bool) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.use_wilder = use_wilder
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one bar and return ATR, or None until the initial window is full."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        self.true_ranges.append(true_range)
        if len(self.true_ranges) < self.period:
            return None
        if self.use_wilder and self.value is not None:
            self.value = (self.value * (self.period - 1) + true_range) / self.period
        else:
            self.value = sum(self.true_ranges) / self.period
        return self.value

    def reset(self) -> None:
        """Clear accumulated bars while preserving the configured calculation mode."""
        self.__init__(self.period, self.use_wilder)


class PineSupertrendState:
    """Reproduce the source Pine v4 SuperTrend assignments bar by bar."""

    def __init__(self, period: int, multiplier: float, use_wilder_atr: bool) -> None:
        if multiplier <= 0:
            raise ValueError("ATR multiplier must be positive")
        self.atr = PineAtrState(period, use_wilder_atr)
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.previous_close: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> tuple[int, bool]:
        """Return `(current_trend, flipped)` after consuming one completed source bar."""
        previous_close = self.previous_close
        self.previous_close = close
        atr = self.atr.update(high, low, close)
        if atr is None:
            return self.trend, False

        source = (high + low) / 2.0
        raw_up = source - self.multiplier * atr
        raw_down = source + self.multiplier * atr
        if self.up is None or self.down is None or previous_close is None:
            self.up = raw_up
            self.down = raw_down
            return self.trend, False

        previous_up = self.up
        previous_down = self.down
        self.up = max(raw_up, previous_up) if previous_close > previous_up else raw_up
        self.down = min(raw_down, previous_down) if previous_close < previous_down else raw_down
        previous_trend = self.trend
        if previous_trend == -1 and close > previous_down:
            self.trend = 1
        elif previous_trend == 1 and close < previous_up:
            self.trend = -1
        return self.trend, self.trend != previous_trend

    def reset(self) -> None:
        """Clear all SuperTrend and ATR state."""
        self.__init__(self.atr.period, self.multiplier, self.atr.use_wilder)


class EmaState:
    """Track the source plot-only EMA without using it as a trade filter."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("EMA period must be positive")
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        """Return the Pine-style EMA value, or None before its SMA seed is complete."""
        if self.value is None:
            self.seed.append(close)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * close + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        """Clear the EMA seed and current value."""
        self.__init__(self.period)


class EmaEnhancedSupertrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 428578 configuration with the original numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    use_wilder_atr: bool = True
    ema_period: PositiveInt = 305
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 77
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.063939
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class EmaEnhancedSupertrendStrategy(Strategy):
    """Trade both directions on the source SuperTrend flips from six-hour bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1-unit quantity maps to ``order_fraction``).
    A flip against an open position closes it reduce-only first and opens the new side only
    in ``on_position_closed`` once the account is flat with nothing pending; it never opens
    while the opposite side is live. Migration-added loss exit (not in the source):
    ``stop_loss_pct`` from the actual average fill (``avg_px_open``) checked on each
    completed bar, so a restarted position is protected without recorded state. A stop hit,
    or a net position without a strategy position record, cancels open orders and latches
    reduce-only closing until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaEnhancedSupertrendStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend = PineSupertrendState(
            config.atr_period,
            config.atr_multiplier,
            config.use_wilder_atr,
        )
        self.ema = EmaState(config.ema_period)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool, live: bool = True) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trend, flipped = self.supertrend.update(high, low, close)
        self.ema.update(close)
        if not live:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        elif in_position and self._stop_hit(high, low, is_long=is_long):
            self._latch_exit(True)
            return
        if not allow_orders or not flipped or self._has_pending_orders():
            return
        self._enter(trend, close, is_long=is_long, is_short=is_short)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False, live=False)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, trend: int, price: float, *, is_long: bool, is_short: bool) -> None:
        """Ignore same-side flips; reverse by closing first and opening only when flat."""
        if (trend == 1 and is_long) or (trend == -1 and is_short):
            return
        side = OrderSide.BUY if trend == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._open(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; unrecorded net positions exit."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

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
        self.supertrend.reset()
        self.ema.reset()
        self._exit_pending = False
        self._deferred_entry = None
