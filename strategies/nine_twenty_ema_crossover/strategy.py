from __future__ import annotations

from datetime import timedelta
from enum import Enum

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nine-twenty-ema-crossover"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class SignalDirection(Enum):
    """Represent the direction of a confirmed EMA crossover."""

    LONG = "long"
    SHORT = "short"


def crossover_direction(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> SignalDirection | None:
    """Return the Pine-compatible crossover direction for two completed bars."""
    if previous_fast <= previous_slow and current_fast > current_slow:
        return SignalDirection.LONG
    if previous_fast >= previous_slow and current_fast < current_slow:
        return SignalDirection.SHORT
    return None


class NineTwentyEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the nine- and twenty-period EMA crossover."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 9
    slow_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223221


class NineTwentyEmaCrossover(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 428058.

    Changelog 2026-09-26: Strategy Refactor V3. The fixed one-unit entry is
    replaced by one managed capital-fraction order (``order_fraction`` maps one
    ETH at the benchmark-window median close) sized against the Runtime exposure
    snapshot. A reversal closes the old side reduce-only first and opens the new
    side only once flat with nothing pending. Added ``stop_loss_pct`` loss exit
    from the actual average fill on completed bars; it, or a position without an
    average entry (e.g. after a restart), cancels open orders and latches
    reduce-only closes until flat.
    """

    def __init__(self, config: NineTwentyEmaCrossoverConfig) -> None:
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.previous_fast_ema: float | None = None
        self.previous_slow_ema: float | None = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_indicators(bar.close.as_double())
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or (
            (is_long or is_short) and self._stop_required(bar, 1 if is_long else -1)
        ):
            self._latch_exit()
            return
        if not self._cross_is_ready():
            return

        direction = crossover_direction(
            self.previous_fast_ema,
            self.previous_slow_ema,
            self.fast_ema.value,
            self.slow_ema.value,
        )
        if direction is None:
            return

        price = bar.close.as_double()
        if direction is SignalDirection.LONG:
            self._enter_or_reverse(direction, is_long, is_short, price)
        else:
            self._enter_or_reverse(direction, is_short, is_long, price)

    def _update_indicators(self, close: float) -> None:
        """Save prior EMA values before consuming the next completed close."""
        if self.fast_ema.has_inputs:
            self.previous_fast_ema = self.fast_ema.value
        if self.slow_ema.has_inputs:
            self.previous_slow_ema = self.slow_ema.value
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)

    def _cross_is_ready(self) -> bool:
        return (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.previous_fast_ema is not None
            and self.previous_slow_ema is not None
        )

    def _enter_or_reverse(
        self,
        direction: SignalDirection,
        already_aligned: bool,
        opposite_position: bool,
        price: float,
    ) -> None:
        """Match Pine's no-pyramiding entry; reverse by closing first, then opening when flat."""
        if already_aligned:
            return
        side = OrderSide.BUY if direction is SignalDirection.LONG else OrderSide.SELL
        if opposite_position:
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry_order(side, price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Size one opening order through the managed decision, then submit it."""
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
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._submit_entry_order(side, price)

    def _stop_required(self, bar: Bar, side: int) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.previous_fast_ema = None
        self.previous_slow_ema = None
        self._exit_pending = False
        self._deferred_entry = None
