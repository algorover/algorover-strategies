from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import floor
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


STRATEGY_SLUG = "hull-moving-average-trend-following"


class HullMovingAverageTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the four-hour Hull moving-average strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    hull_period: PositiveInt = 16
    warmup_days: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _WeightedMovingAverage:
    """Maintain a price-weighted rolling mean with the newest value heaviest."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._denominator = period * (period + 1) / 2

    def update(self, value: float) -> float | None:
        """Append one value and return the WMA, or None during warm-up."""
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        numerator = sum(weight * item for weight, item in enumerate(self._values, start=1))
        return numerator / self._denominator

    def reset(self) -> None:
        self._values.clear()


class _HullMovingAverage:
    """Calculate HMA as WMA(2 * WMA(close, n/2) - WMA(close, n), sqrt(n))."""

    def __init__(self, period: int) -> None:
        half_period = floor(period / 2 + 0.5)
        root_period = floor(sqrt(period) + 0.5)
        self._half = _WeightedMovingAverage(max(1, half_period))
        self._full = _WeightedMovingAverage(period)
        self._root = _WeightedMovingAverage(max(1, root_period))

    def update(self, close: float) -> float | None:
        """Append one close and return the current HMA after all stages initialize."""
        half = self._half.update(close)
        full = self._full.update(close)
        if half is None or full is None:
            return None
        return self._root.update(2 * half - full)

    def reset(self) -> None:
        self._half.reset()
        self._full.reset()
        self._root.reset()


class HullMovingAverageTrendFollowingStrategy(Strategy):
    """Trade the direction of the source Hull moving average for one signal bar.

    The source ``capital_pct=100`` percent-of-equity sizing maps to managed
    ``order_fraction`` 1.0 of ``initial_capital x leverage``. Opening orders go only
    through the shared capital-fraction decision with the Runtime exposure snapshot and
    only when the account is flat (the source closes any position on every bar before a
    new one can open, so no reversal ever sizes against a live opposite side). The added
    ``stop_loss_pct`` loss exit (not in the source) is checked on completed bars against
    the actual average entry price; a hit, or a net position without a strategy position
    record after a restart, latches: cancel open orders and keep closing reduce-only until
    flat with nothing pending, with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: HullMovingAverageTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = _HullMovingAverage(config.hull_period)
        self._previous_hma: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return

        # The source calls close_all on every calculation. An existing position
        # is therefore closed before another single-bar position can be opened.
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if direction > 0:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif direction < 0:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, close: float) -> int:
        """Update the HMA and return 1 for rising, -1 for falling, or 0."""
        current = self._hma.update(close)
        if current is None:
            return 0
        previous = self._previous_hma
        self._previous_hma = current
        if previous is None:
            return 0
        if current > previous:
            return 1
        if current < previous:
            return -1
        return 0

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Stop is rebuilt from the cached average entry each bar, so it survives restarts."""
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
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma.reset()
        self._previous_hma = None
        self._exit_pending = False
