from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-golden-cross-trend-tracking"


class DualEmaGoldenCrossTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 21
    slow_length: PositiveInt = 55
    fixed_stop_enabled: bool = False
    fixed_stop_fraction: PositiveFloat = 0.1
    atr_stop_enabled: bool = True
    atr_length: PositiveInt = 14
    atr_stop_multiple: PositiveFloat = 1.5
    atr_take_profit_multiple: PositiveFloat = 1.0
    trade_asian_session: bool = True
    trade_european_session: bool = True
    trade_us_session: bool = True
    close_outside_sessions: bool = True
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _WilderAtr:
    """Calculate Pine-compatible ATR using a Wilder moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, *, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if not self.initialized:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
                self.initialized = True
            return

        self.value = ((self.period - 1) * self.value + true_range) / self.period

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._previous_close = None
        self._seed.clear()


class DualEmaGoldenCrossTrendTracking(Strategy):
    """Trade both directions on EMA crosses with source-compatible brackets.

    FMZ 432789 uses hourly bars, EMA(21)/EMA(55), ATR(14), and fixed-size
    entries. ATR and optional fixed stops are anchored to the signal bar open,
    matching the Pine source expressions.

    Strategy Refactor V3 replaces the fixed one-contract size with managed
    ``order_fraction`` sizing (the preset maps one BTC at the benchmark-window
    median close) and sends every opening through the shared capital-fraction
    decision with the Runtime exposure snapshot. A cross against an open
    position closes it reduce-only first and defers the new entry (with its
    signal-bar-open bracket anchor) until ``on_position_closed`` proves the
    account flat with no pending orders. At least one of the ATR or fixed stop
    must be enabled; a bracket hit, a session close or a net position without a
    tracked side latches the exit (cancel open orders, keep closing reduce-only)
    until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, mandatory stop and exit latch.
    """

    def __init__(self, config: DualEmaGoldenCrossTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not (config.atr_stop_enabled or config.fixed_stop_enabled):
            raise ValueError("atr_stop_enabled or fixed_stop_enabled is required for a loss exit")
        if config.atr_stop_enabled and not config.fixed_stop_enabled and (
            config.atr_length > config.slow_length
        ):
            raise ValueError("atr_length must not exceed slow_length when only the ATR stop is enabled")
        if not 0.001 <= config.fixed_stop_fraction < 1.0:
            raise ValueError("fixed_stop_fraction must be at least 0.001 and below 1")
        if config.atr_stop_multiple < 0.1:
            raise ValueError("atr_stop_multiple must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._position_side: OrderSide | None = None
        self._atr_stop_price = 0.0
        self._take_profit_price = 0.0
        self._fixed_stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._position_side is not None and self._bracket_hit(bar):
            self._exit_pending = True
        elif in_position and self._position_side is None and not self._has_pending():
            # Net position without a tracked side or bracket: exit rather than hold unprotected.
            self._exit_pending = True
        outside = self.config.close_outside_sessions and not self._can_trade_at(bar.ts_event)
        if outside and (self._position_side is not None or in_position):
            self._exit_pending = True

        if self._exit_pending:
            self._position_side = None
            self._clear_brackets()
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            in_position = False
        if outside:
            self._advance(bar, trade=False)
            return

        side = self._advance(bar, trade=True)
        if side is None or self._has_pending() or side == self._position_side:
            return

        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._position_side = None
            self._clear_brackets()
            self._deferred_entry = (side, bar.open.as_double(), bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, bar.open.as_double(), bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None:
            self._position_side = None
            self._clear_brackets()
            return
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        side, anchor, price = deferred
        self._open(side, anchor, price)

    def _open(self, side: OrderSide, anchor: float, price: float) -> None:
        if self._enter(side, price):
            self._position_side = side
            self._set_brackets(side=side, entry=anchor)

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
    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        """Update indicators and return BUY, SELL, or None for the current bar."""
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )

        side = self._cross_signal(
            previous_fast=self._previous_fast,
            previous_slow=self._previous_slow,
            fast=float(self._fast.value),
            slow=float(self._slow.value),
            ready=trade and self._fast.initialized and self._slow.initialized,
        )
        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = float(self._fast.value)
            self._previous_slow = float(self._slow.value)
        return side

    @staticmethod
    def _cross_signal(
        *,
        previous_fast: float | None,
        previous_slow: float | None,
        fast: float,
        slow: float,
        ready: bool,
    ) -> OrderSide | None:
        """Return the Pine crossover direction for two consecutive EMA values."""
        if not ready or previous_fast is None or previous_slow is None:
            return None
        if previous_fast <= previous_slow and fast > slow:
            return OrderSide.BUY
        if previous_fast >= previous_slow and fast < slow:
            return OrderSide.SELL
        return None

    def _set_brackets(self, *, side: OrderSide, entry: float) -> None:
        atr_distance = self._atr.value * float(self.config.atr_stop_multiple)
        profit_distance = self._atr.value * float(self.config.atr_take_profit_multiple)
        fixed_distance = entry * float(self.config.fixed_stop_fraction)
        direction = 1.0 if side == OrderSide.BUY else -1.0

        if self.config.atr_stop_enabled and self._atr.initialized:
            self._atr_stop_price = entry - direction * atr_distance
            self._take_profit_price = entry + direction * profit_distance
        if self.config.fixed_stop_enabled:
            self._fixed_stop_price = entry - direction * fixed_distance

    def _bracket_hit(self, bar: Bar) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._position_side == OrderSide.BUY:
            return (
                (self._atr_stop_price > 0.0 and low <= self._atr_stop_price)
                or (self._fixed_stop_price > 0.0 and low <= self._fixed_stop_price)
                or (self._take_profit_price > 0.0 and high >= self._take_profit_price)
            )
        if self._position_side == OrderSide.SELL:
            return (
                (self._atr_stop_price > 0.0 and high >= self._atr_stop_price)
                or (self._fixed_stop_price > 0.0 and high >= self._fixed_stop_price)
                or (self._take_profit_price > 0.0 and low <= self._take_profit_price)
            )
        return False

    def _can_trade_at(self, timestamp_ns: int) -> bool:
        exchange_time = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, timezone.utc)
        exchange_time -= timedelta(hours=5)
        minute = exchange_time.hour * 60 + exchange_time.minute
        return (
            self.config.trade_asian_session and self._in_session(minute, 17 * 60, 3 * 60)
        ) or (
            self.config.trade_european_session and self._in_session(minute, 2 * 60, 12 * 60)
        ) or (
            self.config.trade_us_session and self._in_session(minute, 8 * 60, 17 * 60)
        )

    @staticmethod
    def _in_session(minute: int, start: int, end: int) -> bool:
        if start < end:
            return start <= minute < end
        return minute >= start or minute < end

    def _clear_brackets(self) -> None:
        self._atr_stop_price = 0.0
        self._take_profit_price = 0.0
        self._fixed_stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._position_side = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
