from __future__ import annotations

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


STRATEGY_SLUG = "ma-emperor-insiliconot"


def _crossed_over(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def _crossed_under(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""
    return previous_fast >= previous_slow and fast < slow


class _PineLowPass:
    """Reproduce the recursive LowPass variant used by the Pine source."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("LowPass period must be positive")
        self.period = period
        self._alpha = 2.0 / (1.0 + period)
        self._source_values: list[float] = []
        self._filter_values: list[float] = []

    def update(self, source: float) -> float:
        """Append one source value and return the current recursive filter value."""
        source_1 = self._source_values[-1] if self._source_values else 0.0
        source_2 = self._source_values[-2] if len(self._source_values) >= 2 else 0.0
        filter_1 = self._filter_values[-1] if self._filter_values else 0.0
        filter_2 = self._filter_values[-2] if len(self._filter_values) >= 2 else 0.0
        alpha = self._alpha
        value = (
            (alpha - 0.25 * alpha * alpha) * source
            + 0.5 * alpha * alpha * source_1
            - (alpha - 0.75 * alpha * alpha) * source_2
            + 2.0 * (1.0 - alpha) * filter_1
            - (1.0 - alpha) * (1.0 - alpha) * filter_2
        )
        self._source_values.append(source)
        self._filter_values.append(value)
        if len(self._source_values) > 2:
            self._source_values.pop(0)
            self._filter_values.pop(0)
        return value

    def reset(self) -> None:
        self._source_values.clear()
        self._filter_values.clear()


class MaEmperorInsiliconotConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 13
    slow_period: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaEmperorInsiliconot(Strategy):
    """LowPass fast/slow crossover strategy migrated from FMZ strategy 361725.

    The source uses ordinary one-hour close prices because its Heikin-Ashi
    switch is disabled. A bullish crossover enters long, a bearish crossover
    enters short, and an opposite signal flips the open position.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A cross against an open position closes it
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The source has no stop; the added ``stop_loss_pct`` closes when a completed
    bar breaches that distance from the actual average entry (so it also covers a
    restart); a net position without a strategy position record is closed. Risk exits
    latch until flat with nothing pending.
    """

    def __init__(self, config: MaEmperorInsiliconotConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _PineLowPass(config.fast_period)
        self._slow = _PineLowPass(config.slow_period)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if not direction or self._has_pending():
            return

        close = bar.close.as_double()
        if direction > 0 and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif direction < 0 and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> int | None:
        """Update both filters and return 1/-1 for a cross, 0 for none, None while warming."""
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        fast, slow = self._update(bar)
        if previous_fast is None or previous_slow is None:
            return None
        if _crossed_over(previous_fast, previous_slow, fast, slow):
            return 1
        if _crossed_under(previous_fast, previous_slow, fast, slow):
            return -1
        return 0

    def _update(self, bar: Bar) -> tuple[float, float]:
        """Update both filters and return ``(fast_value, slow_value)``."""
        close = bar.close.as_double()
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        self._previous_fast = fast
        self._previous_slow = slow
        return fast, slow

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
