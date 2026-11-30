from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean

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


class PineRsi:
    """Incrementally calculate RSI with Pine's Wilder RMA initialization."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._previous_value: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one value and return RSI, or ``None`` during warm-up."""

        if self._previous_value is None:
            self._previous_value = value
            return None
        change = value - self._previous_value
        self._previous_value = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._average_gain = fmean(self._seed_gains)
            self._average_loss = fmean(self._seed_losses)
        else:
            weight = self.length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.length
            self._average_loss = (self._average_loss * weight + loss) / self.length
        if self._average_loss <= 1e-12:
            return 100.0 if self._average_gain > 1e-12 else None
        ratio = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        """Clear all accumulated values and Wilder averages."""

        self._previous_value = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


def confirmed_pivot_low(values: tuple[float, ...], left: int, right: int) -> bool:
    """Return whether the center value is a confirmed Pine-style pivot low."""

    if len(values) != left + right + 1:
        return False
    candidate = values[left]
    left_values = values[:left]
    right_values = values[left + 1 :]
    return all(candidate <= value for value in left_values) and all(
        candidate < value for value in right_values
    )


def regular_bullish_divergence(
    oscillator: float,
    low: float,
    previous_oscillator: float,
    previous_low: float,
    bars_since_previous: int,
    range_lower: int,
    range_upper: int,
) -> bool:
    """Match the source's higher-RSI-low and lower-price-low entry condition."""

    in_range = range_lower <= bars_since_previous <= range_upper
    return oscillator > previous_oscillator and low < previous_low and in_range


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Match Pine ``ta.crossover`` for a constant threshold."""

    return previous is not None and current > level and previous <= level


class RsiDivergenceSignals:
    """Produce the source's regular bullish entry and midpoint exit signals."""

    def __init__(
        self,
        rsi_period: int,
        pivot_lookback_left: int,
        pivot_lookback_right: int,
        min_lookback_range: int,
        max_lookback_range: int,
    ) -> None:
        self._rsi = PineRsi(rsi_period)
        self._left = pivot_lookback_left
        self._right = pivot_lookback_right
        self._range_lower = min_lookback_range
        self._range_upper = max_lookback_range
        window_size = pivot_lookback_left + pivot_lookback_right + 1
        self._oscillators: deque[float | None] = deque(maxlen=window_size)
        self._lows: deque[float] = deque(maxlen=window_size)
        self._bar_index = -1
        self._previous_rsi: float | None = None
        self._previous_pivot: tuple[float, float, int] | None = None

    def update(self, source: float, low: float) -> tuple[bool, bool]:
        """Return ``(regular_bullish_entry, midpoint_exit)`` for one closed bar."""

        self._bar_index += 1
        oscillator = self._rsi.update(source)
        self._oscillators.append(oscillator)
        self._lows.append(low)
        exit_signal = False
        if oscillator is not None:
            exit_signal = crossed_above(self._previous_rsi, oscillator, 50.0)
            self._previous_rsi = oscillator

        entry_signal = False
        if len(self._oscillators) == self._oscillators.maxlen and all(
            value is not None for value in self._oscillators
        ):
            oscillator_window = tuple(float(value) for value in self._oscillators)
            if confirmed_pivot_low(oscillator_window, self._left, self._right):
                pivot_oscillator = oscillator_window[self._left]
                pivot_low = tuple(self._lows)[self._left]
                if self._previous_pivot is not None:
                    previous_oscillator, previous_low, previous_confirmation = self._previous_pivot
                    # Pine barssince(plFound[1]) excludes the current and previous confirmation bars.
                    bars_since_previous = self._bar_index - previous_confirmation - 1
                    entry_signal = regular_bullish_divergence(
                        pivot_oscillator,
                        pivot_low,
                        previous_oscillator,
                        previous_low,
                        bars_since_previous,
                        self._range_lower,
                        self._range_upper,
                    )
                self._previous_pivot = (pivot_oscillator, pivot_low, self._bar_index)
        return entry_signal, exit_signal

    def reset(self) -> None:
        """Reset all indicator and confirmed-pivot state."""

        self._rsi.reset()
        self._oscillators.clear()
        self._lows.clear()
        self._bar_index = -1
        self._previous_rsi = None
        self._previous_pivot = None


STRATEGY_SLUG = "rsi-divergence-trading-strategy"


class RsiDivergenceTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the executable FMZ 439616 strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_source: str = "close"
    rsi_period: PositiveInt = 14
    pivot_lookback_right: PositiveInt = 5
    pivot_lookback_left: PositiveInt = 5
    max_lookback_range: PositiveInt = 60
    min_lookback_range: PositiveInt = 5
    trade_regular_bullish: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class RsiDivergenceTradingStrategy(Strategy):
    """Trade confirmed regular bullish RSI divergence from FMZ 439616.

    The source enables only the regular bullish entry. Hidden bullish, regular
    bearish, and hidden bearish conditions are plots because their order calls
    are commented out. An open long exits when RSI crosses above 50.

    The source's fixed one-unit order maps to ``order_fraction`` and every entry goes
    through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. The source defines no stop-loss; the added ``stop_loss_pct`` loss exit
    closes reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending; a net position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    _VALID_SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: RsiDivergenceTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.rsi_source not in self._VALID_SOURCES:
            raise ValueError("rsi_source is not supported")
        if config.min_lookback_range > config.max_lookback_range:
            raise ValueError("min_lookback_range must not exceed max_lookback_range")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._signals = RsiDivergenceSignals(
            rsi_period=config.rsi_period,
            pivot_lookback_left=config.pivot_lookback_left,
            pivot_lookback_right=config.pivot_lookback_right,
            min_lookback_range=config.min_lookback_range,
            max_lookback_range=config.max_lookback_range,
        )
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        entry_signal, exit_signal = self._update_signals(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return
        if in_position:
            if exit_signal:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_signal and self.config.trade_regular_bullish:
            self._enter_long(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        """Update the RSI/pivot state and return ``(entry, exit)``."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        sources = {
            "close": close,
            "high": high,
            "low": low,
            "open": open_price,
            "hl2": (high + low) / 2.0,
            "hlc3": (high + low + close) / 3.0,
            "hlcc4": (high + low + close + close) / 4.0,
            "ohlc4": (open_price + high + low + close) / 4.0,
        }
        return self._signals.update(sources[self.config.rsi_source], low)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        """Submit the managed-size long market entry."""

        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
