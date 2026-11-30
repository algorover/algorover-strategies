from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor
from math import sqrt
from statistics import fmean

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-smoothed-rsi-bullish-divergence"


def pine_round(value: float) -> int:
    """Round a positive value with Pine's half-up behavior."""

    return floor(value + 0.5)


class PineRsi:
    """Incrementally calculate RSI with Pine's Wilder RMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one close and return RSI, or ``None`` during warm-up."""

        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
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
        """Clear all accumulated values and averages."""

        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


class RollingWma:
    """Calculate Pine-compatible weighted moving averages."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self._denominator = length * (length + 1) / 2.0

    def update(self, value: float) -> float | None:
        """Return the current WMA after a complete window is available."""

        self._values.append(value)
        if len(self._values) < self.length:
            return None
        numerator = sum(
            item * weight for weight, item in enumerate(self._values, start=1)
        )
        return numerator / self._denominator

    def reset(self) -> None:
        """Clear the rolling window."""

        self._values.clear()


class PineHullRsi:
    """Calculate the source's Hull-smoothed RSI expression."""

    def __init__(self, rsi_period: int) -> None:
        short_length = max(1, rsi_period // 2)
        outer_length = max(1, pine_round(sqrt(rsi_period)))
        self._short = RollingWma(short_length)
        self._long = RollingWma(rsi_period)
        self._outer = RollingWma(outer_length)

    def update(self, rsi: float) -> float | None:
        """Consume one RSI value and return smoothed RSI when ready."""

        short = self._short.update(rsi)
        long = self._long.update(rsi)
        if short is None or long is None:
            return None
        return self._outer.update(2.0 * short - long)

    def reset(self) -> None:
        """Clear all WMA windows."""

        self._short.reset()
        self._long.reset()
        self._outer.reset()


def most_recent_lowest_index(values: tuple[float, ...]) -> int:
    """Return the most recent index of the minimum value."""

    lowest_index = 0
    for index, value in enumerate(values):
        if value <= values[lowest_index]:
            lowest_index = index
    return lowest_index


def bullish_entry_signal(
    rsi_values: tuple[float, ...],
    smoothed_rsi_values: tuple[float, ...],
    source_values: tuple[float, ...],
    rsi_currently_below: float,
    smoothed_rsi_currently_below: float,
    smoothed_rsi_lowest_below: float,
    buy_below_target_pct: float,
    smoothed_rsi_downtrend_length: int,
    minimum_downtrend_length: int,
) -> bool:
    """Evaluate the source entry expression over aligned lookback windows."""

    if not rsi_values or len(rsi_values) != len(source_values) or not smoothed_rsi_values:
        return False
    lowest_rsi_index = most_recent_lowest_index(rsi_values)
    target_source = source_values[lowest_rsi_index] * (1.0 - buy_below_target_pct / 100.0)
    return (
        rsi_values[-1] < rsi_currently_below
        and smoothed_rsi_values[-1] < smoothed_rsi_currently_below
        and min(smoothed_rsi_values) < smoothed_rsi_lowest_below
        and source_values[-1] < target_source
        and smoothed_rsi_downtrend_length >= minimum_downtrend_length
        and rsi_values[-1] > min(rsi_values)
    )


class RsiSmoothedSignals:
    """Produce the source entry and RSI threshold exit signals."""

    def __init__(
        self,
        rsi_period: int,
        divergence_lookback: int,
        rsi_currently_below: float,
        smoothed_rsi_currently_below: float,
        smoothed_rsi_lowest_below: float,
        rsi_sell_above: float,
        buy_below_target_pct: float,
        minimum_downtrend_length: int,
    ) -> None:
        self._rsi = PineRsi(rsi_period)
        self._smoothed_rsi = PineHullRsi(rsi_period)
        self._lookback = divergence_lookback
        self._rsi_values: deque[float] = deque(maxlen=divergence_lookback)
        self._smoothed_values: deque[float] = deque(maxlen=divergence_lookback)
        self._source_values: deque[float] = deque(maxlen=divergence_lookback)
        self._rsi_currently_below = rsi_currently_below
        self._smoothed_rsi_currently_below = smoothed_rsi_currently_below
        self._smoothed_rsi_lowest_below = smoothed_rsi_lowest_below
        self._rsi_sell_above = rsi_sell_above
        self._buy_below_target_pct = buy_below_target_pct
        self._minimum_downtrend_length = minimum_downtrend_length
        self._previous_smoothed: float | None = None
        self._downtrend_length = 0

    def update(self, close: float, target_source: float) -> tuple[bool, bool]:
        """Return ``(long_entry, rsi_exit)`` for one closed bar."""

        rsi = self._rsi.update(close)
        if rsi is None:
            return False, False
        smoothed = self._smoothed_rsi.update(rsi)
        if smoothed is None:
            return False, rsi > self._rsi_sell_above
        if self._previous_smoothed is not None and smoothed < self._previous_smoothed:
            self._downtrend_length += 1
        else:
            self._downtrend_length = 0
        self._previous_smoothed = smoothed
        self._rsi_values.append(rsi)
        self._smoothed_values.append(smoothed)
        self._source_values.append(target_source)
        if len(self._rsi_values) < self._lookback:
            return False, rsi > self._rsi_sell_above
        entry = bullish_entry_signal(
            tuple(self._rsi_values),
            tuple(self._smoothed_values),
            tuple(self._source_values),
            self._rsi_currently_below,
            self._smoothed_rsi_currently_below,
            self._smoothed_rsi_lowest_below,
            self._buy_below_target_pct,
            self._downtrend_length,
            self._minimum_downtrend_length,
        )
        return entry, rsi > self._rsi_sell_above

    def reset(self) -> None:
        """Reset all indicator and lookback state."""

        self._rsi.reset()
        self._smoothed_rsi.reset()
        self._rsi_values.clear()
        self._smoothed_values.clear()
        self._source_values.clear()
        self._previous_smoothed = None
        self._downtrend_length = 0


def protective_exit(
    high: float,
    low: float,
    entry_reference: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> str | None:
    """Return ``stop`` or ``take_profit`` when a protective level is touched.

    A bar touching both levels resolves to the stop. This deterministic ordering
    avoids using unavailable intrabar path information.
    """

    stop_price = entry_reference * (1.0 - stop_loss_pct / 100.0)
    take_profit_price = entry_reference * (1.0 + take_profit_pct / 100.0)
    if low <= stop_price:
        return "stop"
    if high >= take_profit_price:
        return "take_profit"
    return None


class RsiSmoothedRsiBullishDivergenceStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the executable FMZ 443241 inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 1.75
    rsi_period: PositiveInt = 14
    buy_below_target_pct: float = 0.0
    buy_below_target_source: str = "close"
    smoothed_rsi_period: PositiveInt = 10
    rsi_currently_below: PositiveInt = 30
    divergence_lookback: PositiveInt = 25
    smoothed_rsi_lowest_below: PositiveInt = 25
    rsi_sell_above: PositiveInt = 65
    minimum_smoothed_rsi_downtrend: PositiveInt = 3
    smoothed_rsi_currently_below: PositiveInt = 35
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7670952


class RsiSmoothedRsiBullishDivergenceStrategy(Strategy):
    """Trade the long-only RSI and Hull-smoothed RSI signal from FMZ 443241.

    Strategy Refactor V3 (2026-09-26): the opening order goes only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot; the source
    fixed one-BTC ``order_quantity`` maps to ``order_fraction`` at the benchmark-window
    median BTCUSDT close. The source percent stop/take-profit is measured from the actual
    average fill (``avg_px_open``) instead of the signal close, so it survives a restart;
    a position without a strategy record is closed. A protective exit latches: cancel
    open orders and close reduce-only until actually flat with nothing pending.
    """

    _VALID_SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: RsiSmoothedRsiBullishDivergenceStrategyConfig) -> None:
        super().__init__(config)
        if config.buy_below_target_source not in self._VALID_SOURCES:
            raise ValueError("buy_below_target_source is not supported")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.buy_below_target_pct < 0.0:
            raise ValueError("buy_below_target_pct must not be negative")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct < 0.1:
            raise ValueError("take_profit_pct must be at least 0.1")
        self.instrument: Instrument | None = None
        self._signals = RsiSmoothedSignals(
            rsi_period=config.rsi_period,
            divergence_lookback=config.divergence_lookback,
            rsi_currently_below=config.rsi_currently_below,
            smoothed_rsi_currently_below=config.smoothed_rsi_currently_below,
            smoothed_rsi_lowest_below=config.smoothed_rsi_lowest_below,
            rsi_sell_above=config.rsi_sell_above,
            buy_below_target_pct=config.buy_below_target_pct,
            minimum_downtrend_length=config.minimum_smoothed_rsi_downtrend,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        entry_signal, rsi_exit = self._update_signals(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        protected = in_position and self._protective_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or protected:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return
        if in_position:
            if rsi_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if entry_signal:
            self._enter_long(bar.close.as_double())

    def _update_signals(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return ``(long_entry, rsi_exit)``."""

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
        return self._signals.update(close, sources[self.config.buy_below_target_source])

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _protective_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent stop/take-profit from the actual average fill (restart-safe)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return protective_exit(
            high, low, entry, self.config.take_profit_pct, self.config.stop_loss_pct,
        ) is not None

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

    def _enter_long(self, price: float) -> None:
        """Submit one long market entry while flat, sized by the managed decision."""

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
