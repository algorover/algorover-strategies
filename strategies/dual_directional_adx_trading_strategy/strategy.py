from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "dual-directional-adx-trading-strategy"


def classify_adx_signal(
    plus_di: float,
    minus_di: float,
    adx: float,
    long_difference: float,
    short_difference: float,
) -> int:
    """Return 1 for the source long rule, -1 for its short rule, or 0."""
    plus_difference = abs(plus_di - adx)
    minus_difference = abs(minus_di - adx)
    if (
        plus_difference >= long_difference
        and minus_difference >= long_difference
        and adx < plus_di
        and adx > minus_di
    ):
        return 1
    if (
        plus_difference >= short_difference
        and minus_difference >= short_difference
        and adx > plus_di
        and adx < minus_di
    ):
        return -1
    return 0


class AdxSignalEngine:
    """Reproduce the Pine directional-movement recurrence and ADX SMA."""

    def __init__(
        self,
        length: int,
        long_difference: float,
        short_difference: float,
    ) -> None:
        self.length = length
        self.long_difference = long_difference
        self.short_difference = short_difference
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.smoothed_true_range = 0.0
        self.smoothed_plus_movement = 0.0
        self.smoothed_minus_movement = 0.0
        self.dx_values: deque[float] = deque(maxlen=length)

    def update(self, high: float, low: float, close: float) -> int:
        """Consume a completed bar and return the source entry direction."""
        previous_high = self.previous_high if self.previous_high is not None else 0.0
        previous_low = self.previous_low if self.previous_low is not None else 0.0
        previous_close = self.previous_close if self.previous_close is not None else 0.0

        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        upward_move = high - previous_high
        downward_move = previous_low - low
        plus_movement = max(upward_move, 0.0) if upward_move > downward_move else 0.0
        minus_movement = max(downward_move, 0.0) if downward_move > upward_move else 0.0

        self.smoothed_true_range = (
            self.smoothed_true_range
            - self.smoothed_true_range / self.length
            + true_range
        )
        self.smoothed_plus_movement = (
            self.smoothed_plus_movement
            - self.smoothed_plus_movement / self.length
            + plus_movement
        )
        self.smoothed_minus_movement = (
            self.smoothed_minus_movement
            - self.smoothed_minus_movement / self.length
            + minus_movement
        )
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        if self.smoothed_true_range == 0.0:
            return 0
        plus_di = 100.0 * self.smoothed_plus_movement / self.smoothed_true_range
        minus_di = 100.0 * self.smoothed_minus_movement / self.smoothed_true_range
        denominator = plus_di + minus_di
        if denominator == 0.0:
            return 0
        self.dx_values.append(abs(plus_di - minus_di) / denominator * 100.0)
        if len(self.dx_values) < self.length:
            return 0
        adx = sum(self.dx_values) / self.length
        return classify_adx_signal(
            plus_di=plus_di,
            minus_di=minus_di,
            adx=adx,
            long_difference=self.long_difference,
            short_difference=self.short_difference,
        )


class DualDirectionalAdxTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based migration of FMZ strategy 440455."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_length: PositiveInt = 14
    threshold: PositiveFloat = 20.0
    long_difference: PositiveFloat = 10.0
    short_difference: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualDirectionalAdxTradingStrategy(Strategy):
    """Enter or reverse a managed-size position from completed one-hour ADX bars.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the source fixed ``trade_size``). An
    opposite signal closes the open position reduce-only first; the new side is
    deferred to ``on_position_closed`` and opens only once flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when
    a completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending. The
    ADX rule is a state, so after a stop that side is not re-entered until its signal
    switches off.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualDirectionalAdxTradingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = AdxSignalEngine(
            length=config.adx_length,
            long_difference=config.long_difference,
            short_difference=config.short_difference,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self._stopped_direction = 0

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
        direction = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if stop_hit:
            self._stopped_direction = 1 if is_long else -1
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._stopped_direction != 0 and direction != self._stopped_direction:
            self._stopped_direction = 0
        if direction == 0 or self._has_pending_orders():
            return

        if (direction == 1 and is_long) or (direction == -1 and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if direction == self._stopped_direction:
            return
        self._submit_entry(direction, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(direction, price)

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
        if self._has_pending_orders():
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

    def _update_signal(self, bar: Bar) -> int:
        """Update indicator state and return 1, -1, or 0."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: int, price: float) -> None:
        """Submit the source market entry with managed capital-fraction size."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._stopped_direction = 0
        self.signals = AdxSignalEngine(
            length=self.config.adx_length,
            long_difference=self.config.long_difference,
            short_difference=self.config.short_difference,
        )
