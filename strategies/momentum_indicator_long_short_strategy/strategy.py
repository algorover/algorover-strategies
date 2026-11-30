from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TriggerType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "momentum-indicator-long-short-strategy"


class WilderRma:
    """Calculate Pine-style RMA values with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        """Consume one finite input and return the current RMA when initialized."""
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


@dataclass(frozen=True)
class MomentumSignal:
    """Return structure for one completed bar's entry and exit decisions."""

    long_entry: bool
    short_entry: bool
    exit_position: bool
    long_trigger: float | None
    short_trigger: float | None


class MomentumSignalEngine:
    """Reproduce the source DMI, ADX, CCI, and deferred-entry state."""

    def __init__(
        self,
        adx_smoothing: int,
        di_length: int,
        adx_entry: float,
        cci_length: int,
        stop_offset_ticks: int,
    ) -> None:
        self.adx_entry = adx_entry
        self.stop_offset_ticks = stop_offset_ticks
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.previous_plus = 0.0
        self.previous_minus = 0.0
        self.previous_adx: float | None = None
        self.possible_bull = False
        self.possible_bear = False
        self._true_range = WilderRma(di_length)
        self._plus_movement = WilderRma(di_length)
        self._minus_movement = WilderRma(di_length)
        self._adx = WilderRma(adx_smoothing)
        self._closes: deque[float] = deque(maxlen=cci_length)

    @staticmethod
    def _crossover(previous_left: float | None, previous_right: float | None, left: float | None, right: float | None) -> bool:
        return (
            previous_left is not None
            and previous_right is not None
            and left is not None
            and right is not None
            and left > right
            and previous_left <= previous_right
        )

    def update(
        self,
        high: float,
        low: float,
        close: float,
        tick_size: float,
        is_long: bool = False,
        is_short: bool = False,
    ) -> MomentumSignal:
        """Consume one completed bar and return source-equivalent order decisions."""
        prior_high = self.previous_high
        prior_low = self.previous_low
        prior_close = self.previous_close

        if prior_high is None or prior_low is None or prior_close is None:
            plus = 0.0
            minus = 0.0
        else:
            upward_move = high - prior_high
            downward_move = prior_low - low
            true_range = max(high - low, abs(high - prior_close), abs(low - prior_close))
            smoothed_range = self._true_range.update(true_range)
            smoothed_plus = self._plus_movement.update(
                upward_move if upward_move > downward_move and upward_move > 0.0 else 0.0
            )
            smoothed_minus = self._minus_movement.update(
                downward_move if downward_move > upward_move and downward_move > 0.0 else 0.0
            )
            if smoothed_range in (None, 0.0):
                plus = 0.0
                minus = 0.0
            else:
                plus = 100.0 * float(smoothed_plus or 0.0) / smoothed_range
                minus = 100.0 * float(smoothed_minus or 0.0) / smoothed_range

        total = plus + minus
        directional_ratio = abs(plus - minus) / (1.0 if total == 0.0 else total)
        adx = self._adx.update(100.0 * directional_ratio)

        self._closes.append(close)
        cci: float | None = None
        if len(self._closes) == self._closes.maxlen:
            mean = sum(self._closes) / len(self._closes)
            deviation = sum(abs(value - mean) for value in self._closes) / len(self._closes)
            if deviation != 0.0:
                cci = (close - mean) / (0.015 * deviation)

        bull_cross = self._crossover(self.previous_plus, self.previous_minus, plus, minus)
        bear_cross = self._crossover(self.previous_minus, self.previous_plus, minus, plus)
        adx_over_minus = self._crossover(self.previous_adx, self.previous_minus, adx, minus)
        adx_over_plus = self._crossover(self.previous_adx, self.previous_plus, adx, plus)

        self.possible_bull = (
            not is_long and self.possible_bull and not bear_cross
        )
        self.possible_bear = (
            not is_short and self.possible_bear and not bull_cross
        )

        bull_entry = bull_cross
        if bull_entry and plus < self.adx_entry and cci is not None and cci < 0.0:
            self.possible_bull = True
            bull_entry = False
        if self.possible_bull and plus > self.adx_entry and cci is not None and cci > -100.0:
            bull_entry = True

        bear_entry = bear_cross
        if bear_entry and minus < self.adx_entry and cci is not None and cci > 0.0:
            self.possible_bear = True
            bear_entry = False
        if self.possible_bear and minus >= self.adx_entry and cci is not None and cci < 100.0:
            bear_entry = True

        exit_position = (
            (is_short and (bull_cross or adx_over_minus))
            or (is_long and (bear_cross or adx_over_plus))
        )
        long_trigger = (
            prior_low - tick_size * self.stop_offset_ticks
            if bull_entry and prior_low is not None
            else None
        )
        short_trigger = (
            prior_high - tick_size * self.stop_offset_ticks
            if bear_entry and prior_high is not None
            else None
        )

        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        self.previous_plus = plus
        self.previous_minus = minus
        self.previous_adx = adx
        return MomentumSignal(
            long_entry=bull_entry,
            short_entry=bear_entry,
            exit_position=exit_position,
            long_trigger=long_trigger,
            short_trigger=short_trigger,
        )


class MomentumIndicatorLongShortStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based migration of FMZ strategy 430882."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 9
    di_length: PositiveInt = 14
    adx_entry: PositiveFloat = 25.0
    cci_length: PositiveInt = 20
    stop_offset_ticks: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class MomentumIndicatorLongShortStrategy(Strategy):
    """Trade source stop entries and cross exits from completed four-hour bars.

    Managed runtime contract: every stop-market entry goes through the shared
    capital-fraction decision with the Runtime exposure snapshot (the legacy fixed
    1-unit order maps to ``order_fraction``); resting entries count as reserved
    exposure, so an entry that would exceed the envelope is rejected. A replacement
    entry for the same side modifies the resting order's trigger instead of adding a
    second order. An opposite-side entry while a position is open closes that
    position reduce-only first and places the entry only from ``on_position_closed``
    once flat with no pending orders. The source has no loss exit, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    every completed bar; it cancels open orders (including resting entries) and closes
    reduce-only, latching until actually flat with nothing pending. A net position
    without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-enter
    reversal, avg_px_open stop and exit latch.
    """

    def __init__(self, config: MomentumIndicatorLongShortStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 4 * 60 * 60:
            raise ValueError("bar_type must use the source four-hour timeframe")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signals = self._new_signal_engine()
        self._long_entry_order: Order | None = None
        self._short_entry_order: Order | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None

    def _new_signal_engine(self) -> MomentumSignalEngine:
        """Build a clean source-state signal engine."""
        return MomentumSignalEngine(
            adx_smoothing=self.config.adx_smoothing,
            di_length=self.config.di_length,
            adx_entry=self.config.adx_entry,
            cci_length=self.config.cci_length,
            stop_offset_ticks=self.config.stop_offset_ticks,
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
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type and self.instrument is not None:
            self._update_signal(data, is_long=False, is_short=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        signal = self._update_signal(bar, is_long=is_long, is_short=is_short)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            signal = MomentumSignal(
                long_entry=signal.long_entry,
                short_entry=signal.short_entry,
                exit_position=False,
                long_trigger=signal.long_trigger,
                short_trigger=signal.short_trigger,
            )
        closing = False
        if signal.exit_position and in_position:
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
        if signal.short_entry and signal.short_trigger is not None and not is_short:
            closing = self._entry_or_defer(-1, signal.short_trigger, in_position, closing)
        if signal.long_entry and signal.long_trigger is not None and not is_long:
            self._entry_or_defer(1, signal.long_trigger, in_position, closing)

    def _entry_or_defer(self, direction: int, trigger: float, in_position: bool, closing: bool) -> bool:
        """Place a flat entry now, or close the opposite side first and defer it."""
        if not in_position:
            self._submit_entry(direction, trigger)
            return closing
        self._deferred_entry = (direction, trigger)
        if not closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def _update_signal(self, bar: Bar, is_long: bool, is_short: bool) -> MomentumSignal:
        """Update source indicators and return the decision structure for this bar."""
        assert self.instrument is not None
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            tick_size=self.instrument.price_increment.as_double(),
            is_long=is_long,
            is_short=is_short,
        )

    def _submit_entry(self, direction: int, trigger: float) -> None:
        """Submit (or re-trigger) the source stop-market entry with managed size."""
        assert self.instrument is not None
        previous_order = self._long_entry_order if direction == 1 else self._short_entry_order
        try:
            trigger_price = self.instrument.make_price(trigger)
        except ValueError:
            self.log.warning("Entry trigger price is outside instrument limits")
            return
        if previous_order is not None and not previous_order.is_closed:
            # Replace the resting entry's trigger; the quantity was already sized.
            if previous_order.is_open:
                self.modify_order(previous_order, trigger_price=trigger_price)
            return
        quantity = self._qty(trigger)
        if quantity is None:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL,
            quantity=quantity,
            trigger_price=trigger_price,
            trigger_type=TriggerType.LAST_PRICE,
            reduce_only=False,
        )
        if direction == 1:
            self._long_entry_order = order
        else:
            self._short_entry_order = order
        self.submit_order(order)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, trigger = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(direction, trigger)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self._long_entry_order = None
        self._short_entry_order = None
        self._exit_pending = False
        self._deferred_entry = None
