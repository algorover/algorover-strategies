from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


STRATEGY_SLUG = "rsi-trend-reversal-strategy"


class RsiTrendReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source RSI divergence strategy on completed bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 5
    pivot_lookback_right: PositiveInt = 5
    pivot_lookback_left: PositiveInt = 5
    range_upper: PositiveInt = 60
    range_lower: PositiveInt = 5
    enable_regular_bullish: bool = True
    enable_hidden_bullish: bool = True
    enable_regular_bearish: bool = True
    enable_hidden_bearish: bool = False
    exit_rsi_level: PositiveFloat = 75.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0147

    def __post_init__(self) -> None:
        if self.range_lower > self.range_upper:
            raise ValueError("Range lower must not exceed range upper")
        if self.exit_rsi_level > 100.0:
            raise ValueError("Exit RSI level must not exceed 100")


class _WilderRsi:
    """Calculate Pine-compatible RSI using Wilder moving averages."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        """Update with one close and return RSI, or None before initialization."""
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return None
            self.average_gain = sum(self._seed_gains) / self.period
            self.average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period

        self.value = self._value_from_averages(self.average_gain, self.average_loss)
        return self.value

    @staticmethod
    def _value_from_averages(average_gain: float, average_loss: float) -> float:
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    def reset(self) -> None:
        self.previous_close = None
        self.average_gain = None
        self.average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self.value = None


@dataclass(frozen=True)
class _DivergenceSignals:
    """Return all source divergence flags plus the RSI threshold exit."""

    regular_bullish: bool = False
    hidden_bullish: bool = False
    regular_bearish: bool = False
    hidden_bearish: bool = False
    rsi_exit: bool = False


@dataclass(frozen=True)
class _Pivot:
    """Store the confirmation index and candidate values of one RSI pivot."""

    confirmation_index: int
    rsi: float
    price: float


class _DivergenceSignalEngine:
    """Confirm Pine-style RSI pivots and compare consecutive pivot values."""

    def __init__(
        self,
        rsi_period: int,
        pivot_left: int,
        pivot_right: int,
        range_lower: int,
        range_upper: int,
        exit_rsi_level: float = 75.0,
    ) -> None:
        self.rsi = _WilderRsi(rsi_period)
        self.pivot_left = pivot_left
        self.pivot_right = pivot_right
        self.range_lower = range_lower
        self.range_upper = range_upper
        self.exit_rsi_level = exit_rsi_level
        window_size = pivot_left + pivot_right + 1
        self._rsi_values: deque[float] = deque(maxlen=window_size)
        self._lows: deque[float] = deque(maxlen=window_size)
        self._highs: deque[float] = deque(maxlen=window_size)
        self._bar_index = -1
        self._previous_rsi: float | None = None
        self._previous_low_pivot: _Pivot | None = None
        self._previous_high_pivot: _Pivot | None = None

    def update(self, high: float, low: float, close: float) -> _DivergenceSignals:
        """Update one bar and return signals confirmed on this completed bar."""
        self._bar_index += 1
        current_rsi = self.rsi.update(close)
        if current_rsi is None:
            return _DivergenceSignals()

        previous_rsi = self._previous_rsi
        self._previous_rsi = current_rsi
        self._rsi_values.append(current_rsi)
        self._lows.append(low)
        self._highs.append(high)
        rsi_exit = (
            previous_rsi is not None
            and previous_rsi <= self.exit_rsi_level < current_rsi
        )

        required = self.pivot_left + self.pivot_right + 1
        if len(self._rsi_values) < required:
            return _DivergenceSignals(rsi_exit=rsi_exit)

        rsi_values = list(self._rsi_values)
        lows = list(self._lows)
        highs = list(self._highs)
        candidate = self.pivot_left
        regular_bullish = False
        hidden_bullish = False
        regular_bearish = False
        hidden_bearish = False

        if self._is_pivot_low(rsi_values, candidate):
            pivot = _Pivot(self._bar_index, rsi_values[candidate], lows[candidate])
            previous = self._previous_low_pivot
            if previous is not None and self._in_range(previous.confirmation_index):
                regular_bullish = pivot.price < previous.price and pivot.rsi > previous.rsi
                hidden_bullish = pivot.price > previous.price and pivot.rsi < previous.rsi
            self._previous_low_pivot = pivot

        if self._is_pivot_high(rsi_values, candidate):
            pivot = _Pivot(self._bar_index, rsi_values[candidate], highs[candidate])
            previous = self._previous_high_pivot
            if previous is not None and self._in_range(previous.confirmation_index):
                regular_bearish = pivot.price > previous.price and pivot.rsi < previous.rsi
                hidden_bearish = pivot.price < previous.price and pivot.rsi > previous.rsi
            self._previous_high_pivot = pivot

        return _DivergenceSignals(
            regular_bullish=regular_bullish,
            hidden_bullish=hidden_bullish,
            regular_bearish=regular_bearish,
            hidden_bearish=hidden_bearish,
            rsi_exit=rsi_exit,
        )

    def _is_pivot_low(self, values: list[float], candidate: int) -> bool:
        value = values[candidate]
        # Pine selects the most recent equal extreme, so newer bars are strict.
        return value <= min(values[:candidate]) and value < min(values[candidate + 1 :])

    def _is_pivot_high(self, values: list[float], candidate: int) -> bool:
        value = values[candidate]
        return value >= max(values[:candidate]) and value > max(values[candidate + 1 :])

    def _in_range(self, previous_confirmation_index: int) -> bool:
        # Pine evaluates barssince(previous pivot on the prior bar), hence minus one.
        elapsed = self._bar_index - previous_confirmation_index - 1
        return self.range_lower <= elapsed <= self.range_upper

    def reset(self) -> None:
        self.rsi.reset()
        self._rsi_values.clear()
        self._lows.clear()
        self._highs.clear()
        self._bar_index = -1
        self._previous_rsi = None
        self._previous_low_pivot = None
        self._previous_high_pivot = None


class RsiTrendReversalStrategy(Strategy):
    """Trade the FMZ long-only RSI divergence strategy on hourly bars.

    Regular and hidden bullish divergences open one long position.
    A regular bearish divergence or an RSI crossover above 75 closes it. The
    source defines no stop-loss or take-profit order.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 2.0 HYPE ``order_quantity`` maps to
    ``order_fraction``). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: RsiTrendReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _DivergenceSignalEngine(
            rsi_period=int(config.rsi_period),
            pivot_left=int(config.pivot_lookback_left),
            pivot_right=int(config.pivot_lookback_right),
            range_lower=int(config.range_lower),
            range_upper=int(config.range_upper),
            exit_rsi_level=float(config.exit_rsi_level),
        )
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or is_short or self._loss_exit_hit(
                entry, bar.high.as_double(), bar.low.as_double(), is_long=True,
            ):
                self._exit_pending = True
        if self._exit_pending and self._latch_exit(in_position):
            return
        if self._has_pending():
            return

        has_long = self._has_long_position()
        close_signal = signals.rsi_exit or (
            self.config.enable_regular_bearish and signals.regular_bearish
        )
        if has_long and close_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        long_signal = (
            self.config.enable_regular_bullish and signals.regular_bullish
        ) or (
            self.config.enable_hidden_bullish and signals.hidden_bullish
        )
        if not has_long and long_signal:
            self._enter_long(bar.close.as_double())

    def _advance(self, bar: Bar) -> _DivergenceSignals:
        """Update the pure signal engine from one completed OHLC bar."""
        return self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_long_position(self) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return any(position.is_long for position in positions)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
