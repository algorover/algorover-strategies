from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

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


STRATEGY_SLUG = "one-two-three-fisher"


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    """Return PineScript stoch(close, high, low, length)."""
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    """Update the persistent 123 Reversal direction from the source rules."""
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


def fisher_step(
    hl2: float,
    window: tuple[float, ...],
    *,
    previous_value: float,
    previous_fisher: float,
    previous_direction: int,
) -> tuple[float, float, int]:
    """Advance the source Fisher transform and its persistent direction."""
    if not window:
        raise ValueError("window must not be empty")
    highest = max(window)
    lowest = min(window)
    if highest == lowest:
        return previous_value, previous_fisher, previous_direction
    value = 0.66 * ((hl2 - lowest) / (highest - lowest) - 0.5) + 0.67 * previous_value
    clamped = 0.999 if value > 0.99 else -0.999 if value < -0.99 else value
    fisher = 0.5 * log((1.0 + clamped) / (1.0 - clamped)) + 0.5 * previous_fisher
    if fisher > previous_fisher:
        direction = 1
    elif fisher < previous_fisher:
        direction = -1
    else:
        direction = previous_direction
    return value, fisher, direction


def combined_direction(reversal: int, fisher: int, *, trade_reverse: bool) -> int:
    """Combine agreeing component states and optionally reverse the result."""
    direction = reversal if reversal == fisher else 0
    return -direction if trade_reverse else direction


class OneTwoThreeFisherConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 426618 123 Reversal and Fisher combo."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    stochastic_period: PositiveInt = 15
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    fisher_period: PositiveInt = 10
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.767


class OneTwoThreeFisher(Strategy):
    """Faithful migration of the persistent-state combo in FMZ 426618.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1 BTC ``quantity``). A combined-direction flip closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source exits only on a
    disagreement or flip, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: OneTwoThreeFisherConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            prefix, _, origin = source.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{prefix}-{origin}",
            )
        history = max(config.stochastic_period, config.fisher_period, 3)
        self.highs: deque[float] = deque(maxlen=history)
        self.lows: deque[float] = deque(maxlen=history)
        self.closes: deque[float] = deque(maxlen=history)
        self.hl2_values: deque[float] = deque(maxlen=history)
        self.raw_stochastic: deque[float] = deque(maxlen=config.stochastic_k_smoothing)
        self.fast_values: deque[float] = deque(maxlen=config.stochastic_d_period)
        self._reversal = 0
        self._fisher_direction = 0
        self._fisher_value = 0.0
        self._fisher = 0.0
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
            self._process(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._process(bar)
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
        if direction is None or self._has_pending_orders():
            return
        close = bar.close.as_double()
        if direction == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if direction == 1 and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif direction == -1 and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _process(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.hl2_values.append((high + low) / 2.0)
        if len(self.closes) < self.config.stochastic_period:
            return
        raw = stochastic_value(
            close,
            tuple(self.highs)[-self.config.stochastic_period :],
            tuple(self.lows)[-self.config.stochastic_period :],
        )
        if raw is None:
            return
        self.raw_stochastic.append(raw)
        if len(self.raw_stochastic) < self.config.stochastic_k_smoothing:
            return
        fast = sum(self.raw_stochastic) / len(self.raw_stochastic)
        self.fast_values.append(fast)
        if (
            len(self.fast_values) < self.config.stochastic_d_period
            or len(self.hl2_values) < self.config.fisher_period
        ):
            return
        slow = sum(self.fast_values) / len(self.fast_values)
        self._reversal = reversal_state(
            tuple(self.closes)[-3:],  # type: ignore[arg-type]
            fast=fast,
            slow=slow,
            level=self.config.stochastic_level,
            previous=self._reversal,
        )
        self._fisher_value, self._fisher, self._fisher_direction = fisher_step(
            self.hl2_values[-1],
            tuple(self.hl2_values)[-self.config.fisher_period :],
            previous_value=self._fisher_value,
            previous_fisher=self._fisher,
            previous_direction=self._fisher_direction,
        )
        direction = combined_direction(
            self._reversal,
            self._fisher_direction,
            trade_reverse=self.config.trade_reverse,
        )
        return direction

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.hl2_values.clear()
        self.raw_stochastic.clear()
        self.fast_values.clear()
        self._reversal = 0
        self._fisher_direction = 0
        self._fisher_value = 0.0
        self._fisher = 0.0
        self._exit_pending = False
        self._deferred_entry = None
