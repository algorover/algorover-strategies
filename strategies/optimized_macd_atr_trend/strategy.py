from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A crossed strictly above series B."""
    return previous_a <= previous_b and a > b


def long_entry_signal(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    open_price: float,
    close_price: float,
    has_previous_close: bool,
) -> bool:
    """Evaluate the complete FMZ long-entry predicate."""
    return (
        crossed_over(previous_macd, previous_signal, macd, signal)
        and macd < 0.0
        and has_previous_close
        and close_price > open_price
    )


def bracket_prices(
    close_price: float,
    atr: float,
    stop_multiplier: float,
    take_profit_multiplier: float,
) -> tuple[float, float]:
    """Return the fixed stop and take-profit prices captured on entry."""
    return (
        close_price - atr * stop_multiplier,
        close_price + atr * take_profit_multiplier,
    )


class _MacdSignal:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)


class _WilderAtr:
    """Pine-compatible true range average using Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._ranges: list[float] = []
        self._previous_close: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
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
            self._ranges.append(true_range)
            if len(self._ranges) == self._period:
                self.value = sum(self._ranges) / self._period
                self.initialized = True
            return
        self.value = (
            self.value * (self._period - 1) + true_range
        ) / self._period


STRATEGY_SLUG = "optimized-macd-atr-trend"


class OptimizedMacdAtrTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    risk_percent: PositiveFloat = 2.0
    atr_stop_multiplier: PositiveFloat = 2.0
    atr_take_profit_multiplier: PositiveFloat = 5.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class OptimizedMacdAtrTrend(Strategy):
    """Long-only daily MACD crossover strategy with fixed ATR brackets.

    The FMZ source calculates ATR with a length of five on its daily source
    bars. Its risk percentage input is retained for configuration fidelity but
    is not used by the source strategy. Stops take precedence when a daily bar
    touches both bracket levels because intrabar ordering is unavailable.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the legacy 100% balance allocation maps to
    ``order_fraction`` 1.0 at venue leverage 1. The entry-time ATR stop is the loss
    exit. Every bracket exit latches: cancel open orders and keep closing reduce-only
    until actually flat with nothing pending. An open position without bracket state
    (for example after a restart, when the entry-time ATR is unknown) is closed through
    the same latch rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket exit latch and
    restart protection.
    """

    def __init__(self, config: OptimizedMacdAtrTrendConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_multiplier < 0.1:
            raise ValueError("atr_stop_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _MacdSignal(
            int(config.fast_length),
            int(config.slow_length),
            int(config.signal_smoothing),
        )
        self._atr = _WilderAtr(5)
        self._previous_macd = 0.0
        self._previous_signal = 0.0
        self._has_previous_macd = False
        self._has_previous_close = False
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
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_signal = self._advance(bar, trade=True)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if self._exit_pending or (in_position and self._bracket_hit(bar)):
            if self._latch_exit(in_position):
                return
            in_position = False
        if entry_signal is None or self._has_pending() or in_position:
            return

        if entry_signal:
            close = bar.close.as_double()
            stop_price, take_profit_price = bracket_prices(
                close,
                self._atr.value,
                float(self.config.atr_stop_multiplier),
                float(self.config.atr_take_profit_multiplier),
            )
            if self._enter(close):
                self._stop_price = stop_price
                self._take_profit_price = take_profit_price

    def _bracket_hit(self, bar: Bar) -> bool:
        """Entry-time ATR brackets; missing bracket state or a short net position exits."""
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True
        return (
            bar.low.as_double() <= self._stop_price
            or bar.high.as_double() >= self._take_profit_price
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_macd = self._previous_macd
        previous_signal = self._previous_signal
        had_previous_close = self._has_previous_close
        self._macd.update(close)
        self._atr.update(high, low, close)
        self._has_previous_close = True
        if not self._macd.initialized or not self._atr.initialized:
            return None
        macd = self._macd.line
        signal = self._macd.signal
        self._previous_macd = macd
        self._previous_signal = signal
        had_previous_macd = self._has_previous_macd
        self._has_previous_macd = True
        if not trade:
            return None
        if not had_previous_macd:
            return False
        return long_entry_signal(
            previous_macd,
            previous_signal,
            macd,
            signal,
            open_price,
            close,
            had_previous_close,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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
        self._exit_pending = False
        self._macd = _MacdSignal(
            int(self.config.fast_length),
            int(self.config.slow_length),
            int(self.config.signal_smoothing),
        )
        self._atr = _WilderAtr(5)
        self._previous_macd = 0.0
        self._previous_signal = 0.0
        self._has_previous_macd = False
        self._has_previous_close = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
