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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-rate-of-change-momentum"


@dataclass(frozen=True)
class MomentumUpdate:
    """A completed KST value and its persistent Pine-style direction."""

    value: float
    direction: int


class DualRocMomentumSignal:
    """Compute the four smoothed ROC components used by the FMZ source."""

    def __init__(
        self,
        periods: tuple[int, int, int, int],
        smoothings: tuple[int, int, int, int],
        weights: tuple[float, float, float, float],
        reverse: bool,
    ) -> None:
        self.periods = periods
        self.smoothings = smoothings
        self.weights = weights
        self.reverse = reverse
        self._closes: deque[float] = deque(maxlen=max(periods) + 1)
        self._roc_windows = tuple(
            deque(maxlen=smoothing) for smoothing in smoothings
        )
        self._direction = 0

    def update(self, close: float) -> MomentumUpdate | None:
        self._closes.append(close)
        closes = list(self._closes)

        for index, period in enumerate(self.periods):
            if len(closes) <= period:
                continue
            anchor = closes[-period - 1]
            roc = 100.0 * (close - anchor) / anchor
            self._roc_windows[index].append(roc)

        if any(
            len(window) < smoothing
            for window, smoothing in zip(self._roc_windows, self.smoothings)
        ):
            return None

        components = tuple(sum(window) / len(window) for window in self._roc_windows)
        value = sum(weight * component for weight, component in zip(self.weights, components))
        if value > 0.0:
            self._direction = 1
        elif value < 0.0:
            self._direction = -1

        direction = -self._direction if self.reverse else self._direction
        return MomentumUpdate(value=value, direction=direction)

    def reset(self) -> None:
        self._closes.clear()
        for window in self._roc_windows:
            window.clear()
        self._direction = 0


class DualRateOfChangeMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_period_1: PositiveInt = 6
    roc_period_2: PositiveInt = 10
    roc_period_3: PositiveInt = 15
    roc_period_4: PositiveInt = 20
    smoothing_1: PositiveInt = 10
    smoothing_2: PositiveInt = 10
    smoothing_3: PositiveInt = 9
    smoothing_4: PositiveInt = 15
    weight_1: PositiveFloat = 1.0
    weight_2: PositiveFloat = 2.0
    weight_3: PositiveFloat = 3.0
    weight_4: PositiveFloat = 4.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualRateOfChangeMomentum(Strategy):
    """Trade the persistent sign of the FMZ four-component KST oscillator.

    FMZ strategy 432967 uses hourly bars. Each component is a percentage rate
    of change followed by a simple moving average. Positive momentum targets a
    long position, negative momentum targets a short position, and an exact
    zero retains the prior direction. The optional reverse input negates the
    target direction. The source defines no stop-loss or take-profit orders.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A direction reversal closes the position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price and latches (cancel open orders, keep closing) until flat with
    nothing pending; the stopped side is not re-entered until the direction changes.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, exit latch and same-side re-entry block after a stop.
    """

    def __init__(self, config: DualRateOfChangeMomentumConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = DualRocMomentumSignal(
            periods=(
                int(config.roc_period_1),
                int(config.roc_period_2),
                int(config.roc_period_3),
                int(config.roc_period_4),
            ),
            smoothings=(
                int(config.smoothing_1),
                int(config.smoothing_2),
                int(config.smoothing_3),
                int(config.smoothing_4),
            ),
            weights=(
                float(config.weight_1),
                float(config.weight_2),
                float(config.weight_3),
                float(config.weight_4),
            ),
            reverse=config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self._blocked_signal = 0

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
            self._signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        update = self._signal.update(bar.close.as_double())
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
            self._blocked_signal = 1 if is_long else -1
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if update is None or update.direction == 0 or self._has_pending():
            return

        if self._blocked_signal:
            if update.direction == self._blocked_signal:
                # Same side as the stopped position: wait until the direction changes.
                return
            self._blocked_signal = 0
        if (update.direction > 0 and is_long) or (update.direction < 0 and is_short):
            return

        if is_long or is_short:
            # Close first; the replacement opens only once actually flat.
            self._deferred_entry = (update.direction, bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(update.direction, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(direction, price)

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

    def _enter(self, direction: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
        self._blocked_signal = 0
