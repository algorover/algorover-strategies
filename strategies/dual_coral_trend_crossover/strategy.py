from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "dual-coral-trend-crossover"


@dataclass
class EmaState:
    """Maintain the recursive EMA used by Pine Script's ``ta.ema``."""

    period: int
    value: float | None = None

    def update(self, sample: float) -> float:
        """Update the EMA and return its current value."""
        if self.value is None:
            self.value = sample
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * sample + (1.0 - alpha) * self.value
        return self.value


@dataclass
class CoralTrendState:
    """Maintain the two EMA stages of one Coral Trend line."""

    period: int
    constant_d: float

    def __post_init__(self) -> None:
        self._ema = EmaState(self.period)
        self._smooth_ema = EmaState(self.period)

    def update(self, close: float) -> float:
        """Return the Coral Trend value for the latest completed close."""
        ema_value = self._ema.update(close)
        smooth_ema = self._smooth_ema.update(ema_value)
        return smooth_ema + self.constant_d * (ema_value - smooth_ema)

    def reset(self) -> None:
        """Clear both recursive EMA stages."""
        self._ema.value = None
        self._smooth_ema.value = None


def crossed_above(
    previous_first: float | None,
    previous_second: float | None,
    current_first: float,
    current_second: float,
) -> bool:
    """Match Pine Script crossover semantics for two completed-bar values."""
    if previous_first is None or previous_second is None:
        return False
    return current_first > current_second and previous_first <= previous_second


class DualCoralTrendCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only dual Coral Trend crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    smoothing_period_1: PositiveInt = 3
    constant_d_1: float = 0.2
    smoothing_period_2: PositiveInt = 6
    constant_d_2: float = 0.2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class DualCoralTrendCrossover(Strategy):
    """Enter long when the first Coral Trend crosses above the second.

    The source strategy has no signal-driven exit, stop-loss, or take-profit.

    Strategy Refactor V3 (2026-09-25): the opening order is sized by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``order_quantity``). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualCoralTrendCrossoverConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._first = CoralTrendState(config.smoothing_period_1, config.constant_d_1)
        self._second = CoralTrendState(config.smoothing_period_2, config.constant_d_2)
        self._previous_first: float | None = None
        self._previous_second: float | None = None

    def _validate_config(self) -> None:
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not isfinite(self.config.constant_d_1):
            raise ValueError("constant_d_1 must be finite")
        if not isfinite(self.config.constant_d_2):
            raise ValueError("constant_d_2 must be finite")
        required_days = max(self.config.smoothing_period_1, self.config.smoothing_period_2) * 2
        if self.config.warmup_days < required_days:
            raise ValueError(f"warmup_days must be at least {required_days}")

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
            self._update_trends(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_trends(bar.close.as_double())
        self._deferred_entry = None
        if self._guard_exit(bar.high.as_double(), bar.low.as_double()):
            return
        if not signal or self._has_pending():
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            return
        self._open(OrderSide.BUY, bar.close.as_double())

    def _update_trends(self, close: float) -> bool:
        current_first = self._first.update(close)
        current_second = self._second.update(close)
        signal = crossed_above(
            self._previous_first,
            self._previous_second,
            current_first,
            current_second,
        )
        self._previous_first = current_first
        self._previous_second = current_second
        return signal

    # --- Strategy Refactor V3: managed opening, loss exit and exit latch -------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _guard_exit(self, high: float, low: float) -> bool:
        """Run the loss exit and the exit latch; True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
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
        # Scaled by 100 so the exact boundary is not missed by float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, price: float) -> None:
        """Open ``side``; an opposite position is closed reduce-only first and the entry deferred."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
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
        self._first.reset()
        self._second.reset()
        self._previous_first = None
        self._previous_second = None
