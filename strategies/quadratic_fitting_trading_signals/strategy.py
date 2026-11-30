from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "quadratic-fitting-trading-signals"


def _pine_period(pivot_width: int) -> int:
    """Return Pine's round(p / 2) + 1 result for a positive integer p."""
    return (pivot_width + 1) // 2 + 1


def detect_center_pivots(
    upper_fits: list[float],
    lower_fits: list[float],
    pivot_width: int,
) -> tuple[bool, bool]:
    """Return the source buy/sell flags from chronological fitted values."""
    required = pivot_width + 2
    if len(upper_fits) < required or len(lower_fits) < required:
        return False, False

    period = _pine_period(pivot_width)
    upper = upper_fits[-required:]
    lower = lower_fits[-required:]
    center_index = required - 1 - period
    comparison_indices = [
        required - 1 - lookback
        for lookback in range(1, pivot_width + 2)
        if lookback != period
    ]
    buy = all(upper[index] < upper[center_index] for index in comparison_indices)
    sell = all(lower[index] > lower[center_index] for index in comparison_indices)
    return buy, sell


class _QuadraticSignalEngine:
    """Evaluate the FMZ rolling formulas and their delayed center pivots."""

    def __init__(self, fit_length: int, pivot_width: int) -> None:
        self.fit_length = fit_length
        self.pivot_width = pivot_width
        self._bar_index = -1
        self._indices: deque[float] = deque(maxlen=fit_length)
        self._highs: deque[float] = deque(maxlen=fit_length)
        self._lows: deque[float] = deque(maxlen=fit_length)
        fit_history = pivot_width + 2
        self._upper_fits: deque[float] = deque(maxlen=fit_history)
        self._lower_fits: deque[float] = deque(maxlen=fit_history)

    def update(self, high: float, low: float) -> tuple[bool, bool]:
        self._bar_index += 1
        self._indices.append(float(self._bar_index))
        self._highs.append(high)
        self._lows.append(low)
        if len(self._indices) < self.fit_length:
            return False, False

        upper = self._fit(list(self._highs))
        lower = self._fit(list(self._lows))
        if upper is None or lower is None:
            return False, False
        self._upper_fits.append(upper)
        self._lower_fits.append(lower)
        return detect_center_pivots(
            list(self._upper_fits),
            list(self._lower_fits),
            self.pivot_width,
        )

    def _fit(self, values: list[float]) -> float | None:
        """Return the current fitted value using the source formula verbatim."""
        x1 = list(self._indices)
        x2 = [sqrt(value) for value in x1]
        length = float(self.fit_length)
        sum_x1 = sum(x1)
        sum_x2 = sum(x2)
        s11 = sum_x2 - sqrt(sum_x1) / length
        s12 = sum(a * b for a, b in zip(x1, x2)) - sum_x1 * sum_x2 / length
        s22 = sum(sqrt(value) for value in x2) - sqrt(sum_x2) / length
        sy1 = sum(y * x for y, x in zip(values, x1)) - sum(values) * sum_x1 / length
        sy2 = sum(y * x for y, x in zip(values, x2)) - sum(values) * sum_x2 / length
        if s12 < 0.0:
            return None
        denominator = s22 * s11 - sqrt(s12)
        if denominator == 0.0:
            return None
        b2 = (sy1 * s22 - sy2 * s12) / denominator
        b3 = (sy2 * s11 - sy1 * s12) / denominator
        mean_x1 = sum_x1 / length
        mean_x2 = sum_x2 / length
        mean_y = sum(values) / length
        b1 = mean_y - b2 * mean_x1 - b3 * mean_x2
        return b1 + b2 * x1[-1] + b3 * x2[-1]

    def reset(self) -> None:
        self._bar_index = -1
        self._indices.clear()
        self._highs.clear()
        self._lows.clear()
        self._upper_fits.clear()
        self._lower_fits.clear()




class QuadraticFittingTradingSignalsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fit_length: PositiveInt = 30
    pivot_width: PositiveInt = 6
    max_pyramid_legs: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.037


class QuadraticFittingTradingSignals(Strategy):
    """Trade both sides when the fitted high or low curve forms a center pivot.

    This ports FMZ strategy 427677 on one-hour bars. A buy flag is emitted when
    the delayed upper fit is greater than all source-selected neighbors; a sell
    flag uses the inverse comparison on the lower fit. Same-side signals add one
    unit up to five units (``max_pyramid_legs``). An opposite signal reverses to
    one unit.

    Strategy Refactor V3: the source fixed unit (1 contract, up to 5 units) is
    mapped to one managed ``order_fraction`` leg per signal with at most
    ``max_pyramid_legs`` legs; the static invariant
    ``order_fraction * max_pyramid_legs <= max_total_exposure_fraction`` is
    validated. Every leg is sized by the shared capital-fraction decision with the
    Runtime exposure snapshot, and at most one order is live at a time, so there
    are no same-event legs. Held legs are derived from the actual position cost
    basis. A reversal closes reduce-only first and opens one leg only in
    ``on_position_closed`` once flat with nothing pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance
    from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing
    pending.
    """

    def __init__(self, config: QuadraticFittingTradingSignalsConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * max_pyramid_legs exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = _QuadraticSignalEngine(
            fit_length=int(config.fit_length),
            pivot_width=int(config.pivot_width),
        )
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
            self._engine.update(data.high.as_double(), data.low.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell = self._engine.update(bar.high.as_double(), bar.low.as_double())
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
        if self._has_pending() or not (buy or sell):
            return
        # The source submits short after long when both flags occur, so short wins.
        side = OrderSide.SELL if sell else OrderSide.BUY
        close = bar.close.as_double()
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            self._flip(side, close)
            return
        if self._open_legs() >= int(self.config.max_pyramid_legs):
            return
        self._enter(side, close)

    def _leg_budget(self) -> float:
        c = self.config
        return float(c.initial_capital) * float(c.leverage) * float(c.order_fraction)

    def _open_legs(self) -> int:
        """Legs held, derived from the actual position cost basis."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0
        assert self.instrument is not None
        position = positions[0]
        cost = (
            float(position.quantity) * float(position.avg_px_open)
            * float(self.instrument.multiplier)
        )
        return max(1, round(cost / self._leg_budget()))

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
        """Close the opposite position first; open one leg only once actually flat."""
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._engine.reset()
        self._exit_pending = False
        self._deferred_entry = None
