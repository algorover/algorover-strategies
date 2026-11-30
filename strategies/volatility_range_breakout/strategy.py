from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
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


STRATEGY_SLUG = "volatility-range-breakout"
SOURCE_NAMES = frozenset({"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"})
EXIT_TYPES = frozenset({"Volatility MA", "Range Crossover"})


class VolatilityRangeBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the volatility range breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    average_length: PositiveInt = 100
    volatility_length: PositiveInt = 100
    volatility_source: str = "close"
    exit_source: str = "close"
    exit_type: str = "Volatility MA"
    max_pyramiding: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.15


@dataclass(frozen=True)
class VolatilityRangeSignals:
    """Signal snapshot returned after a completed bar is processed."""

    long_entry: bool = False
    long_exit: bool = False
    short_entry: bool = False
    short_exit: bool = False


class VolatilityRangeSignalModel:
    """Pure rolling-bar model matching the source strategy calculations."""

    def __init__(
        self,
        average_length: int,
        volatility_length: int,
        volatility_source: str = "close",
        exit_source: str = "close",
        exit_type: str = "Volatility MA",
    ) -> None:
        if average_length <= 0 or volatility_length <= 0:
            raise ValueError("Lengths must be positive")
        if volatility_source not in SOURCE_NAMES:
            raise ValueError(f"Unsupported volatility source: {volatility_source}")
        if exit_source not in SOURCE_NAMES:
            raise ValueError(f"Unsupported exit source: {exit_source}")
        if exit_type not in EXIT_TYPES:
            raise ValueError(f"Unsupported exit type: {exit_type}")

        self.average_length = average_length
        self.volatility_length = volatility_length
        self.volatility_source = volatility_source
        self.exit_source = exit_source
        self.exit_type = exit_type
        self._volatility_values: deque[float] = deque(maxlen=volatility_length)
        self._high_bands: deque[float] = deque(maxlen=average_length)
        self._low_bands: deque[float] = deque(maxlen=average_length)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_exit_source: float | None = None
        self._previous_high_band: float | None = None
        self._previous_low_band: float | None = None
        self._previous_average: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> VolatilityRangeSignals:
        """Update one completed bar and return the four source-compatible signals."""
        values = {"open": open_, "high": high, "low": low, "close": close}
        values["hl2"] = (high + low) / 2.0
        values["hlc3"] = (high + low + close) / 3.0
        values["hlcc4"] = (high + low + close + close) / 4.0
        values["ohlc4"] = (open_ + high + low + close) / 4.0
        volatility_value = values[self.volatility_source]
        exit_value = values[self.exit_source]
        self._volatility_values.append(volatility_value)

        high_band = low_band = average = None
        if len(self._volatility_values) == self.volatility_length:
            highest = max(self._volatility_values)
            lowest = min(self._volatility_values)
            denominator = highest + lowest
            volatility = 2.0 * (highest - lowest) / denominator if denominator != 0.0 else float("nan")
            self._high_bands.append(close + close * volatility)
            self._low_bands.append(close - close * volatility)
            if len(self._high_bands) == self.average_length and volatility != 0.0:
                # The source function applies one constant weight to every term,
                # so its custom "wma" is an arithmetic mean unless that weight is zero.
                high_band = sum(self._high_bands) / self.average_length
                low_band = sum(self._low_bands) / self.average_length
                average = (high_band + low_band) / 2.0

        signals = VolatilityRangeSignals()
        ready = (
            high_band is not None
            and low_band is not None
            and average is not None
            and self._previous_high_band is not None
            and self._previous_low_band is not None
            and self._previous_average is not None
            and self._previous_high is not None
            and self._previous_low is not None
            and self._previous_exit_source is not None
            and isfinite(high_band)
            and isfinite(low_band)
        )
        if ready:
            assert high_band is not None and low_band is not None and average is not None
            assert self._previous_high_band is not None and self._previous_low_band is not None
            assert self._previous_average is not None and self._previous_high is not None
            assert self._previous_low is not None and self._previous_exit_source is not None
            long_entry = self._previous_high <= self._previous_high_band and high > high_band
            short_entry = self._previous_low >= self._previous_low_band and low < low_band
            long_threshold = average if self.exit_type == "Volatility MA" else high_band
            previous_long_threshold = (
                self._previous_average
                if self.exit_type == "Volatility MA"
                else self._previous_high_band
            )
            short_threshold = average if self.exit_type == "Volatility MA" else low_band
            previous_short_threshold = (
                self._previous_average
                if self.exit_type == "Volatility MA"
                else self._previous_low_band
            )
            signals = VolatilityRangeSignals(
                long_entry=long_entry,
                long_exit=self._previous_exit_source >= previous_long_threshold
                and exit_value < long_threshold,
                short_entry=short_entry,
                short_exit=self._previous_exit_source <= previous_short_threshold
                and exit_value > short_threshold,
            )

        self._previous_high = high
        self._previous_low = low
        self._previous_exit_source = exit_value
        self._previous_high_band = high_band
        self._previous_low_band = low_band
        self._previous_average = average
        return signals

    def reset(self) -> None:
        """Clear all rolling values and crossover state."""
        self._volatility_values.clear()
        self._high_bands.clear()
        self._low_bands.clear()
        self._previous_high = None
        self._previous_low = None
        self._previous_exit_source = None
        self._previous_high_band = None
        self._previous_low_band = None
        self._previous_average = None


class VolatilityRangeBreakout(Strategy):
    """Bidirectional volatility-band breakout strategy.

    Changelog 2026-09-26: Strategy Refactor V3. Each same-side entry (at most the
    source ``max_pyramiding`` legs) is one managed ``order_fraction`` leg sized against
    the Runtime exposure snapshot, replacing the fixed 1-unit ``trade_size`` (1 HYPE at
    the benchmark-window median close); ``order_fraction x max_pyramiding`` must fit
    the envelope. A reversal closes reduce-only first and opens only once flat with
    nothing pending. Added a percent loss exit from the actual average fill
    (``stop_loss_pct``) on completed bars with a reduce-only exit latch.
    """

    def __init__(self, config: VolatilityRangeBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction * config.max_pyramiding > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramiding exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.signal_model = VolatilityRangeSignalModel(
            average_length=config.average_length,
            volatility_length=config.volatility_length,
            volatility_source=config.volatility_source,
            exit_source=config.exit_source,
            exit_type=config.exit_type,
        )
        self._same_side_entries = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_model(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._update_model(bar)
        instrument_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if in_position and self._same_side_entries == 0:
            # Restart with an open position: it holds at least one entry.
            self._same_side_entries = 1
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if is_long and (signals.long_exit or signals.short_entry):
            self._same_side_entries = 0
            if signals.short_entry and not signals.short_exit:
                self._deferred_entry = (OrderSide.SELL, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if is_short and (signals.short_exit or signals.long_entry):
            self._same_side_entries = 0
            if signals.long_entry and not signals.long_exit:
                self._deferred_entry = (OrderSide.BUY, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if signals.long_entry and not signals.long_exit and not is_short:
            self._enter(OrderSide.BUY, close)
        if signals.short_entry and not signals.short_exit and not is_long:
            self._enter(OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._same_side_entries = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _update_model(self, bar: Bar) -> VolatilityRangeSignals:
        return self.signal_model.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        if self.instrument is None or self._same_side_entries >= self.config.max_pyramiding:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._same_side_entries += 1

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal_model.reset()
        self._same_side_entries = 0
        self._exit_pending = False
        self._deferred_entry = None
