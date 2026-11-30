from __future__ import annotations

from collections import deque
from datetime import timedelta
from decimal import Decimal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-strategy"

def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def long_entry_signal(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    trend_ema: float,
    trend_sma: float,
) -> bool:
    """Return the source long signal without adding entry filters."""
    return crossover(previous_macd, previous_signal, macd, signal) and trend_sma < trend_ema


def exit_levels(average_entry: float, take_profit_1: float, take_profit_2: float) -> tuple[float, float]:
    """Return the two long take-profit prices as a fixed pair."""
    return average_entry * (1.0 + take_profit_1), average_entry * (1.0 + take_profit_2)


class _MovingAverage:
    """Reproduce a selectable PineScript SMA or EMA."""

    def __init__(self, period: int, *, simple: bool) -> None:
        self.period = period
        self.simple = simple
        self.values: deque[float] = deque(maxlen=period)
        self.ema = ExponentialMovingAverage(period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period if self.simple else self.ema.initialized

    @property
    def value(self) -> float:
        if self.simple:
            return sum(self.values) / len(self.values)
        return self.ema.value

    def update_raw(self, value: float) -> None:
        self.values.append(value)
        if not self.simple:
            self.ema.update_raw(value)

    def reset(self) -> None:
        self.values.clear()
        self.ema.reset()


class _Macd:
    """Reproduce MACD with independently selectable average types."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        *,
        simple_source: bool,
        simple_signal: bool,
    ) -> None:
        self.fast = _MovingAverage(fast_period, simple=simple_source)
        self.slow = _MovingAverage(slow_period, simple=simple_source)
        self.signal = _MovingAverage(signal_period, simple=simple_signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class _Atr:
    """Reproduce the source Wilder-style ATR recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.count = 0
        self.value = 0.0
        self.previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.count >= self.period

    def update(self, high: float, low: float, close: float) -> None:
        if self.previous_close is None:
            true_range = high - low
            self.value = true_range
        else:
            true_range = max(
                high - low,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
            self.value += (true_range - self.value) / self.period
        self.previous_close = close
        self.count += 1

    def reset(self) -> None:
        self.count = 0
        self.value = 0.0
        self.previous_close = None


class MacdStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 39
    fast_length: PositiveInt = 7
    slow_length: PositiveInt = 14
    signal_smoothing: PositiveInt = 3
    simple_oscillator: bool = False
    simple_signal: bool = True
    take_profit_1_pct: PositiveFloat = 2.0
    take_profit_1_qty_pct: PositiveFloat = 10.0
    take_profit_2_pct: PositiveFloat = 5.0
    take_profit_2_qty_pct: PositiveFloat = 50.0
    stop_atr_multiplier: PositiveFloat = 3.5
    atr_period: PositiveInt = 6
    max_entries: PositiveInt = 2
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.02
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.048


class MacdStrategy(Strategy):
    """Bar-based migration of FMZ strategy 392636.

    Each of the at most ``max_entries`` source pyramid legs (one per entry-signal bar, never
    while an order is pending) is an opening order sized by the shared managed capital-fraction
    decision with the Runtime exposure snapshot, so earlier legs count as current gross exposure.
    ``order_fraction`` replaces the source fixed ``order_cash_value`` (100 USDT per leg at
    ``initial_capital`` 5000 and leverage 1). Construction rejects
    ``order_fraction * max_entries > max_total_exposure_fraction``. The source ATR stop is kept;
    when a position has no recorded stop (for example after a restart) it is rebuilt from the
    actual average entry price minus ``stop_atr_multiplier`` ATR. A stop breach cancels open
    orders and latches reduce-only closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop rebuild and exit latch.
    """

    def __init__(self, config: MacdStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_entries exceeds exposure envelope")
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.take_profit_1_pct >= config.take_profit_2_pct:
            raise ValueError("The first take-profit percentage must be below the second")
        if config.take_profit_1_qty_pct + config.take_profit_2_qty_pct > 100.0:
            raise ValueError("Combined take-profit quantities must not exceed one hundred percent")

        self.instrument: Instrument | None = None
        self.trend_ema = ExponentialMovingAverage(config.ribbon_period)
        self.trend_sma = _MovingAverage(config.ribbon_period, simple=True)
        self.macd = _Macd(
            config.fast_length,
            config.slow_length,
            config.signal_smoothing,
            simple_source=config.simple_oscillator,
            simple_signal=config.simple_signal,
        )
        self.atr = _Atr(config.atr_period)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.active_stop: float | None = None
        self.take_profit_1: float | None = None
        self.take_profit_2: float | None = None
        self.peak_quantity = 0.0
        self.entry_count = 0
        self.entry_submitted = False
        self.take_profit_1_submitted = False
        self.take_profit_2_submitted = False
        self.had_position = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        exiting = False
        if trade:
            self._synchronize_position()
            in_position = self._is_long()
            if in_position and self.active_stop is None:
                self._rebuild_stop()
            stop_hit = in_position and (
                self.active_stop is None or close < self.active_stop
            )
            if self._exit_pending or stop_hit:
                exiting = self._latch_exit(in_position)
            elif in_position and not self._has_pending_orders():
                self._take_profit_if_triggered(high)

        self.trend_ema.update_raw(close)
        self.trend_sma.update_raw(close)
        self.macd.update_raw(close)
        self.atr.update(high, low, close)
        if not (
            self.trend_ema.initialized
            and self.trend_sma.initialized
            and self.macd.initialized
            and self.atr.initialized
        ):
            return

        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if not trade or exiting or previous_macd is None or previous_signal is None:
            return
        entry_signal = long_entry_signal(
            previous_macd=previous_macd,
            previous_signal=previous_signal,
            macd=macd,
            signal=signal,
            trend_ema=self.trend_ema.value,
            trend_sma=self.trend_sma.value,
        )
        if not entry_signal:
            return

        # The source stop follows the latest signal close, even when pyramiding is full.
        self.active_stop = close - self.config.stop_atr_multiplier * self.atr.value
        if self.entry_count < self.config.max_entries and not self._has_pending_orders():
            self._enter(close)

    def _rebuild_stop(self) -> None:
        """Restore a missing stop from the actual average entry price and current ATR."""
        if not self.atr.initialized:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return
        self.active_stop = entry - self.config.stop_atr_multiplier * self.atr.value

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

    def _synchronize_position(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            if self.had_position:
                self._reset_position_state()
            return
        position = positions[0]
        self.had_position = True
        quantity = position.quantity.as_double()
        self.peak_quantity = max(self.peak_quantity, quantity)
        if self.entry_submitted:
            self.entry_count += 1
            self.entry_submitted = False
        self.take_profit_1, self.take_profit_2 = exit_levels(
            position.avg_px_open,
            self.config.take_profit_1_pct / 100.0,
            self.config.take_profit_2_pct / 100.0,
        )

    def _take_profit_if_triggered(self, high: float) -> None:
        if self.take_profit_1 is None or self.take_profit_2 is None:
            return
        if high >= self.take_profit_2 and not self.take_profit_2_submitted:
            fraction = self.config.take_profit_2_qty_pct / 100.0
            if not self.take_profit_1_submitted:
                fraction += self.config.take_profit_1_qty_pct / 100.0
                self.take_profit_1_submitted = True
            self.take_profit_2_submitted = True
            self._submit_partial_exit(fraction)
        elif high >= self.take_profit_1 and not self.take_profit_1_submitted:
            self.take_profit_1_submitted = True
            self._submit_partial_exit(self.config.take_profit_1_qty_pct / 100.0)

    def _submit_partial_exit(self, fraction: float) -> None:
        assert self.instrument is not None
        quantity_value = Decimal(str(self.peak_quantity * fraction))
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated exit quantity is invalid: {quantity_value}")
            return
        if quantity.as_double() <= 0.0:
            self.log.warning("Calculated exit quantity is zero")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def _enter(self, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_submitted = True

    def _qty(self, price: float):
        """Size one pyramid leg from the Runtime snapshot; earlier legs count as gross."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _is_long(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _reset_position_state(self) -> None:
        self.active_stop = None
        self.take_profit_1 = None
        self.take_profit_2 = None
        self.peak_quantity = 0.0
        self.entry_count = 0
        self.entry_submitted = False
        self.take_profit_1_submitted = False
        self.take_profit_2_submitted = False
        self.had_position = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.trend_ema.reset()
        self.trend_sma.reset()
        self.macd.reset()
        self.atr.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._reset_position_state()
        self._exit_pending = False
