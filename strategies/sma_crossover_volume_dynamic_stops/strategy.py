from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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


STRATEGY_SLUG = "sma-crossover-volume-dynamic-stops"


class RollingSma:
    """Calculate a Pine-style SMA after a complete window is available."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        """Add one value and return the current complete-window average."""
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period


@dataclass(frozen=True)
class SignalDecision:
    """Describe the entry direction and active-position exit for one bar."""

    direction: str | None
    exit_reason: str | None


class SignalEngine:
    """Reproduce the source SMA, volume, percentage-exit, and bar-time rules."""

    def __init__(
        self,
        fast_sma_period: int,
        slow_sma_period: int,
        volume_sma_period: int,
        stop_loss_pct: float,
        take_profit_pct: float,
        max_bars_in_trade: int,
    ) -> None:
        self.fast_sma = RollingSma(fast_sma_period)
        self.slow_sma = RollingSma(slow_sma_period)
        self.volume_sma = RollingSma(volume_sma_period)
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_bars_in_trade = max_bars_in_trade
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.bar_index = -1
        self.long_entry_bar_index: int | None = None
        self.short_entry_bar_index: int | None = None
        self.position_direction: str | None = None
        self.entry_reference_price: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> SignalDecision:
        """Return signals from one completed bar, with protective exits first."""
        self.bar_index += 1
        exit_reason = self._protective_exit(high, low)
        timed_direction = self._expired_direction()
        if (
            exit_reason is None
            and timed_direction is not None
            and timed_direction == self.position_direction
        ):
            exit_reason = "MAX_BARS"

        fast = self.fast_sma.update(close)
        slow = self.slow_sma.update(close)
        average_volume = self.volume_sma.update(volume)
        direction = None
        if fast is not None and slow is not None and average_volume is not None:
            crossed_above = (
                self.previous_fast is not None
                and self.previous_slow is not None
                and self.previous_fast <= self.previous_slow
                and fast > slow
            )
            crossed_below = (
                self.previous_fast is not None
                and self.previous_slow is not None
                and self.previous_fast >= self.previous_slow
                and fast < slow
            )
            if crossed_above and volume > average_volume:
                direction = "LONG"
            elif crossed_below and volume < average_volume:
                direction = "SHORT"
        if fast is not None and slow is not None:
            self.previous_fast = fast
            self.previous_slow = slow
        return SignalDecision(direction, exit_reason)

    def record_entry(self, direction: str, reference_price: float) -> None:
        """Record the signal-bar price and source entry index after submission."""
        self.position_direction = direction
        self.entry_reference_price = reference_price
        if direction == "LONG":
            self.long_entry_bar_index = self.bar_index
        else:
            self.short_entry_bar_index = self.bar_index

    def record_exit(self) -> None:
        """Clear the active logical position without altering source timers."""
        self.position_direction = None
        self.entry_reference_price = None

    def _protective_exit(self, high: float, low: float) -> str | None:
        """Use stop priority when both percentage levels occur in one bar."""
        if self.position_direction is None or self.entry_reference_price is None:
            return None
        entry = self.entry_reference_price
        if self.position_direction == "LONG":
            if low <= entry * (1.0 - self.stop_loss_pct / 100.0):
                return "STOP_LOSS"
            if high >= entry * (1.0 + self.take_profit_pct / 100.0):
                return "TAKE_PROFIT"
        else:
            if high >= entry * (1.0 + self.stop_loss_pct / 100.0):
                return "STOP_LOSS"
            if low <= entry * (1.0 - self.take_profit_pct / 100.0):
                return "TAKE_PROFIT"
        return None

    def _expired_direction(self) -> str | None:
        """Reset expired Pine entry indices and return an active matching side."""
        expired = None
        if (
            self.long_entry_bar_index is not None
            and self.bar_index - self.long_entry_bar_index >= self.max_bars_in_trade
        ):
            self.long_entry_bar_index = None
            if self.position_direction == "LONG":
                expired = "LONG"
        if (
            self.short_entry_bar_index is not None
            and self.bar_index - self.short_entry_bar_index >= self.max_bars_in_trade
        ):
            self.short_entry_bar_index = None
            if self.position_direction == "SHORT":
                expired = "SHORT"
        return expired


class SmaCrossoverVolumeDynamicStopsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 458238 one-hour bar strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 7
    slow_sma_period: PositiveInt = 25
    volume_sma_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    max_bars_in_trade: PositiveInt = 50
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class SmaCrossoverVolumeDynamicStops(Strategy):
    """Bar-based migration of the FMZ SMA crossover and volume strategy.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 BTC order is mapped to
    ``leverage x order_fraction`` of initial capital (median daily BTCUSDT close
    63924.6 over the benchmark window) and every opening order goes through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    the account is flat with no pending orders. The source percentage stop, target and
    bar-count exits remain; any exit cancels orders and latches reduce-only closes until
    flat with nothing pending. A position the signal engine does not know (for example
    after a restart) re-anchors the percentage levels and bar timer to the actual average
    fill (``avg_px_open``), or is closed when there is no position record.
    """

    def __init__(self, config: SmaCrossoverVolumeDynamicStopsConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        if config.fast_sma_period >= config.slow_sma_period:
            raise ValueError("fast_sma_period must be less than slow_sma_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def _new_signal_engine(self) -> SignalEngine:
        """Build an independent signal engine from immutable configuration."""
        return SignalEngine(
            fast_sma_period=self.config.fast_sma_period,
            slow_sma_period=self.config.slow_sma_period,
            volume_sma_period=self.config.volume_sma_period,
            stop_loss_pct=self.config.stop_loss_pct,
            take_profit_pct=self.config.take_profit_pct,
            max_bars_in_trade=self.config.max_bars_in_trade,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        unprotected = in_position and not self._ensure_protection("LONG" if is_long else "SHORT")
        decision = self._update_signal(bar)
        exit_hit = in_position and (unprotected or decision.exit_reason is not None)
        if self._exit_pending or exit_hit:
            self.signals.record_exit()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif decision.exit_reason is not None:
            # The engine tracked an entry that never became a position: cancel and forget it.
            self.cancel_all_orders(iid)
            self.signals.record_exit()
            return
        if self._has_pending():
            return
        if decision.direction is None:
            return
        if (decision.direction == "LONG" and is_long) or (decision.direction == "SHORT" and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self.signals.record_exit()
            self._deferred_entry = (decision.direction, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._submit_entry(decision.direction, close)

    def _ensure_protection(self, direction: str) -> bool:
        """Re-anchor the source exits to the actual fill when the engine lost the position."""
        if (
            self.signals.position_direction == direction
            and self.signals.entry_reference_price is not None
        ):
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return False
        self.signals.record_entry(direction, entry)
        return True

    def _update_signal(self, bar: Bar) -> SignalDecision:
        """Update calculations from one completed source-timeframe bar."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(direction, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _has_pending(self) -> bool:
        """Return whether this strategy owns an active or inflight order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, direction: str, reference_price: float) -> None:
        """Submit one managed-size market entry and retain its signal-bar price."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)
        self.signals.record_entry(direction, reference_price)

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
        self.signals = self._new_signal_engine()
        self._exit_pending = False
        self._deferred_entry = None
