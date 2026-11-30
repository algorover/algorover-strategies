from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


STRATEGY_SLUG = "schaff-trend-cycle-momentum-following"


def stc_signal(
    previous_stc: float,
    stc: float,
    lower: float,
    upper: float,
) -> str | None:
    """Return the target side produced by the FMZ crossover rules."""
    if previous_stc <= lower and stc > lower:
        return "LONG"
    if previous_stc >= upper and stc < upper:
        return "SHORT"
    return None


class _FixedStochastic:
    """Normalize one series over a fixed window using Pine fixnan behavior."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.last_valid: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update(self, value: float) -> float:
        self.values.append(value)
        if not self.initialized:
            return self.last_valid if self.last_valid is not None else 0.0
        lowest = min(self.values)
        highest = max(self.values)
        if highest == lowest:
            return self.last_valid if self.last_valid is not None else 0.0
        self.last_valid = 100.0 * (value - lowest) / (highest - lowest)
        return self.last_valid

    def reset(self) -> None:
        self.values.clear()
        self.last_valid = None


class _SchaffTrendCycle:
    """Calculate the FMZ STC pipeline from closing prices."""

    def __init__(
        self,
        fast_length: int,
        slow_length: int,
        cycle_length: int,
        d1_length: int,
        d2_length: int,
    ) -> None:
        self.fast = ExponentialMovingAverage(fast_length)
        self.slow = ExponentialMovingAverage(slow_length)
        self.macd_stochastic = _FixedStochastic(cycle_length)
        self.d1 = ExponentialMovingAverage(d1_length)
        self.d1_stochastic = _FixedStochastic(cycle_length)
        self.d2 = ExponentialMovingAverage(d2_length)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.fast.initialized
            and self.slow.initialized
            and self.macd_stochastic.initialized
            and self.d1.initialized
            and self.d1_stochastic.initialized
            and self.d2.initialized
        )

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        macd = self.fast.value - self.slow.value
        k = self.macd_stochastic.update(macd)
        self.d1.update_raw(k)
        kd = self.d1_stochastic.update(self.d1.value)
        self.d2.update_raw(kd)
        self.value = min(100.0, max(0.0, self.d2.value))

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.macd_stochastic.reset()
        self.d1.reset()
        self.d1_stochastic.reset()
        self.d2.reset()
        self.value = 0.0


class SchaffTrendCycleMomentumFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the Schaff Trend Cycle momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 23
    slow_length: PositiveInt = 50
    cycle_length: PositiveInt = 10
    d1_length: PositiveInt = 3
    d2_length: PositiveInt = 3
    upper: PositiveFloat = 75.0
    lower: PositiveFloat = 25.0
    warmup_days: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.016


class SchaffTrendCycleMomentumFollowing(Strategy):
    """Bar-based migration of FMZ strategy 430757.

    Strategy Refactor V3: the source fixed ``order_quantity`` (1 HYPE, one netting order
    that also reversed the old side) is replaced by the shared managed capital-fraction
    decision with the Runtime exposure snapshot; ``order_fraction`` 0.0122 maps 1 HYPE at
    the benchmark-window median close (61.133 USDT) onto 5000 initial capital at
    leverage 1. A signal against an open position closes reduce-only first and opens the
    new side only in ``on_position_closed`` once flat with nothing pending. The source has
    no loss exit, so V3 adds ``stop_loss_pct`` from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits
    cancel open orders and latch reduce-only closes until actually flat with nothing
    pending (no entry on that path).
    """

    def __init__(self, config: SchaffTrendCycleMomentumFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if not 0.0 < config.lower < config.upper < 100.0:
            raise ValueError("STC thresholds must satisfy 0 < lower < upper < 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.stc = _SchaffTrendCycle(
            config.fast_length,
            config.slow_length,
            config.cycle_length,
            config.d1_length,
            config.d2_length,
        )
        self.previous_stc: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        target_side = self._process_bar(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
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
        if target_side is None or self._has_pending():
            return
        close = bar.close.as_double()
        if target_side == "LONG":
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif target_side == "SHORT":
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _process_bar(self, bar: Bar, *, trade: bool) -> str | None:
        """Advance the STC and return the source target side on a live bar."""
        self.stc.update_raw(bar.close.as_double())
        if not self.stc.initialized:
            return None

        current_stc = self.stc.value
        previous_stc = self.previous_stc
        self.previous_stc = current_stc
        if not trade or previous_stc is None:
            return None
        return stc_signal(
            previous_stc,
            current_stc,
            self.config.lower,
            self.config.upper,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.stc.reset()
        self.previous_stc = None
        self._exit_pending = False
        self._deferred_entry = None
