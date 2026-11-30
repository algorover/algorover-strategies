"""Ehlers Deviation-Scaled Moving Average calculations."""

from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DeviationScaledMovingAverage:
    """Incrementally calculate John Ehlers' DSMA without look-ahead."""

    def __init__(self, period: int) -> None:
        if isinstance(period, bool) or not isinstance(period, int) or period < 4:
            raise ValueError("period must be an integer of at least 4")
        self.period = period
        a1 = math.exp(-1.414 * math.pi / (0.5 * period))
        b1 = 2.0 * a1 * math.cos(math.radians(1.414 * 180.0 / (0.5 * period)))
        self.c2 = b1
        self.c3 = -(a1 * a1)
        self.c1 = 1.0 - self.c2 - self.c3
        self.prices: deque[float] = deque(maxlen=3)
        self.zeros: deque[float] = deque(maxlen=2)
        self.filters: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, price: float) -> float:
        """Consume one price and return the current deviation-scaled average."""
        if not math.isfinite(price):
            raise ValueError("price must be finite")
        price = float(price)
        self.prices.append(price)
        zero = self.prices[-1] - self.prices[-3] if len(self.prices) == 3 else 0.0
        prior_zero = self.zeros[-1] if self.zeros else 0.0
        prior_filter = self.filters[-1] if self.filters else 0.0
        second_prior_filter = self.filters[-2] if len(self.filters) >= 2 else 0.0
        filtered = (
            self.c1 * (zero + prior_zero) / 2.0
            + self.c2 * prior_filter
            + self.c3 * second_prior_filter
        )
        self.zeros.append(zero)
        self.filters.append(filtered)
        if self.value is None:
            self.value = price
            return self.value
        rms = math.sqrt(sum(item * item for item in self.filters) / self.period)
        scaled = filtered / rms if rms > 0.0 else 0.0
        alpha = min(1.0, max(0.0, abs(scaled) * 5.0 / self.period))
        self.value = alpha * price + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.prices.clear()
        self.zeros.clear()
        self.filters.clear()
        self.value = None


def validate_parameters(
    fast_period: int,
    slow_period: int,
    order_fraction: float,
) -> None:
    """Validate ordered DSMA periods and the managed opening fraction."""
    for name, period in (("fast_period", fast_period), ("slow_period", slow_period)):
        if isinstance(period, bool) or not isinstance(period, int) or period < 4:
            raise ValueError(f"{name} must be an integer of at least 4")
    if fast_period >= slow_period:
        raise ValueError("fast_period must be smaller than slow_period")
    if not math.isfinite(order_fraction) or not 0.0 < order_fraction <= 1.0:
        raise ValueError("order_fraction must be finite and in (0, 1]")


def dsma_cross_direction(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> str | None:
    """Return the direction of a newly completed fast/slow DSMA cross."""
    if previous_fast <= previous_slow and fast > slow:
        return "LONG"
    if previous_fast >= previous_slow and fast < slow:
        return "SHORT"
    return None


def position_actions(
    direction: str | None,
    is_long: bool,
    is_short: bool,
) -> tuple[bool, str | None]:
    """Return whether to close and which side to target on this signal bar.

    When ``close`` is true the target side is opened only after the close has
    left the account flat with no pending orders.
    """
    if is_long and direction == "SHORT":
        return True, "SHORT"
    if is_short and direction == "LONG":
        return True, "LONG"
    if not is_long and not is_short and direction in {"LONG", "SHORT"}:
        return False, direction
    return False, None


STRATEGY_SLUG = "ehlers-dsma-trend"


class EhlersDsmaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 20
    slow_period: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class EhlersDsmaTrend(Strategy):
    """Trade completed-bar crossings of fast and slow Ehlers DSMAs.

    Managed runtime contract: one netting position. Openings go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. An
    opposite cross closes the open position reduce-only first and opens the new
    side only in ``on_position_closed`` once flat with no pending orders. The
    added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar
    breaches the percentage from the actual average entry, then latches (cancel
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EhlersDsmaTrendConfig) -> None:
        super().__init__(config)
        validate_parameters(
            config.fast_period,
            config.slow_period,
            config.order_fraction,
        )
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast = DeviationScaledMovingAverage(config.fast_period)
        self.slow = DeviationScaledMovingAverage(config.slow_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data: object) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self.previous_fast, self.previous_slow = self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        target = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if target is None or self._pending():
            return
        close_position, enter_direction = position_actions(target, is_long, is_short)
        if enter_direction is None:
            return
        side = OrderSide.BUY if enter_direction == "LONG" else OrderSide.SELL
        close = bar.close.as_double()
        if close_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        """Update both DSMAs and return the completed-bar cross direction."""
        prior_fast = self.previous_fast
        prior_slow = self.previous_slow
        current_fast, current_slow = self._update(bar)
        self.previous_fast = current_fast
        self.previous_slow = current_slow
        if prior_fast is None or prior_slow is None:
            return None
        return dsma_cross_direction(prior_fast, prior_slow, current_fast, current_slow)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._pending():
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
        if self._pending():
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

    def _update(self, bar: Bar) -> tuple[float, float]:
        close = bar.close.as_double()
        return self.fast.update(close), self.slow.update(close)

    def _enter(self, side: OrderSide, close: float) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(self.order_factory.market(self.config.instrument_id, side, quantity))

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

    def _pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.previous_fast = None
        self.previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
