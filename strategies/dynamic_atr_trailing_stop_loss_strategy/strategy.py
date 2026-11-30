from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-atr-trailing-stop-loss-strategy"


class WilderAtr:
    """Calculate Pine-compatible true range with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class AtrTrail:
    """Maintain the recursive ATR trail used by the Pine source."""

    def __init__(self, period: int, multiplier: float) -> None:
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.atr = WilderAtr(period)
        self.multiplier = multiplier
        self.value: float | None = None
        self._previous_source: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Update the recursive trail and return its current value when ready."""
        self.atr.update(high, low, close)
        if self.atr.value is None:
            self._previous_source = close
            return None

        previous_trail = self.value if self.value is not None else 0.0
        previous_source = self._previous_source
        distance = self.multiplier * self.atr.value
        if close > previous_trail and previous_source is not None and previous_source > previous_trail:
            self.value = max(previous_trail, close - distance)
        elif close < previous_trail and previous_source is not None and previous_source < previous_trail:
            self.value = min(previous_trail, close + distance)
        elif close > previous_trail:
            self.value = close - distance
        else:
            self.value = close + distance
        self._previous_source = close
        return self.value

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self._previous_source = None


@dataclass(frozen=True)
class TrailSignals:
    """Return the fast-over-slow entry and fast-under-slow exit events."""

    enter_long: bool
    exit_long: bool


def evaluate_trail_crosses(
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float | None,
    slow: float | None,
) -> TrailSignals:
    """Evaluate strict Pine crossover and crossunder events."""
    if previous_fast is None or previous_slow is None or fast is None or slow is None:
        return TrailSignals(enter_long=False, exit_long=False)
    return TrailSignals(
        enter_long=previous_fast <= previous_slow and fast > slow,
        exit_long=previous_fast >= previous_slow and fast < slow,
    )


class DynamicAtrTrailingStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 434976."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 5
    fast_multiplier: PositiveFloat = 0.5
    slow_period: PositiveInt = 10
    slow_multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023


class DynamicAtrTrailingStopLossStrategy(Strategy):
    """Trade daily fast and slow ATR trail crosses from FMZ 434976.

    The long entry goes only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (the source used a fixed 1-unit order) and only when
    flat with no pending orders. The crossunder exit and the added ``stop_loss_pct``
    loss exit (not in the source, checked on completed bars from the actual average
    entry price) close reduce-only; the stop latches (cancel open orders, keep closing)
    until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DynamicAtrTrailingStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fast_trail = AtrTrail(config.fast_period, float(config.fast_multiplier))
        self.slow_trail = AtrTrail(config.slow_period, float(config.slow_multiplier))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        fast = self.fast_trail.update(high, low, close)
        slow = self.slow_trail.update(high, low, close)
        signals = evaluate_trail_crosses(
            self._previous_fast,
            self._previous_slow,
            fast,
            slow,
        )
        self._previous_fast = fast
        self._previous_slow = slow
        if not allow_orders:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and (is_short or self._stop_hit(high, low))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals.exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signals.enter_long and not in_position and not self._has_pending():
            self._submit_long_entry(close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_long_entry(self, price: float) -> None:
        """Submit the long entry sized by the managed capital-fraction decision."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_trail.reset()
        self.slow_trail.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._exit_pending = False
