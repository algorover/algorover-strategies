from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "double-bollinger-bands-breakout"


def _stop_hit(avg_entry: float | None, high: float, low: float, pct: float, *, is_long: bool) -> bool:
    """Percent stop from the actual average fill; unknown entry fails closed."""
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class DoubleBollingerBandsBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    inner_multiplier: PositiveFloat = 0.25
    outer_multiplier: PositiveFloat = 1.5
    take_profit_ticks: float = 0.0
    stop_loss_ticks: float = 0.0
    trailing_stop_points: float = 0.0
    trailing_offset_ticks: float = 0.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class _DoubleBandState:
    """Compute an SMA and population deviation over the SMA series."""

    def __init__(self, length: int, inner_multiplier: float, outer_multiplier: float) -> None:
        self.length = length
        self.inner_multiplier = inner_multiplier
        self.outer_multiplier = outer_multiplier
        self._closes: deque[float] = deque(maxlen=length)
        self._means: deque[float] = deque(maxlen=length)
        self.middle: float | None = None
        self.inner_upper: float | None = None
        self.inner_lower: float | None = None
        self.outer_upper: float | None = None
        self.outer_lower: float | None = None

    @property
    def initialized(self) -> bool:
        return self.outer_upper is not None

    def update(self, close: float) -> None:
        self._closes.append(close)
        if len(self._closes) < self.length:
            return

        moving_average = sum(self._closes) / self.length
        self._means.append(moving_average)
        self.middle = moving_average
        if len(self._means) < self.length:
            return

        mean_of_means = sum(self._means) / self.length
        variance = sum((value - mean_of_means) ** 2 for value in self._means) / self.length
        deviation = sqrt(variance)
        inner_width = deviation * self.inner_multiplier
        outer_width = deviation * self.outer_multiplier
        self.inner_upper = moving_average + inner_width
        self.inner_lower = moving_average - inner_width
        self.outer_upper = moving_average + outer_width
        self.outer_lower = moving_average - outer_width

    def reset(self) -> None:
        self._closes.clear()
        self._means.clear()
        self.middle = None
        self.inner_upper = None
        self.inner_lower = None
        self.outer_upper = None
        self.outer_lower = None


class DoubleBollingerBandsBreakout(Strategy):
    """Trade FMZ double-band breakouts and close on outer-band or SMA exits.

    Managed runtime: opening orders go only through the shared capital-fraction decision
    with the Runtime exposure snapshot (the fixed ``trade_size`` becomes
    ``order_fraction``). An opposite entry closes the open position reduce-only first and
    opens only once ``on_position_closed`` proves the account flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) and the source exits cancel
    open orders and close reduce-only through a latch that holds until actually flat with
    nothing pending. The FMZ tick/trailing inputs remain unimplemented.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, flat-gated reverse entry,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DoubleBollingerBandsBreakoutConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.bands = _DoubleBandState(
            config.length,
            config.inner_multiplier,
            config.outer_multiplier,
        )
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._previous_middle: float | None = None
        self._previous_outer_upper: float | None = None
        self._previous_outer_lower: float | None = None
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        entry_side, exit_long, exit_short = self._update_state(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_required(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if not self.bands.initialized:
            return
        if self._has_pending():
            return

        opposite_entry = (is_long and entry_side == OrderSide.SELL) or (
            is_short and entry_side == OrderSide.BUY
        )
        should_exit = (is_long and exit_long) or (is_short and exit_short)

        if opposite_entry:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (entry_side, bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if should_exit:
            self._latch_exit(in_position)
            return
        if not in_position and entry_side is not None:
            self._enter(entry_side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        """Submit an opposite entry only after the existing position is actually flat."""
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

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            avg, bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _update_state(self, bar: Bar) -> tuple[OrderSide | None, bool, bool]:
        """Update the two-stage bands and return entry and exit decisions."""
        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        self.bands.update(current_close)

        decisions = self._signals(
            previous_open=self._previous_open,
            previous_close=self._previous_close,
            previous_middle=self._previous_middle,
            previous_outer_upper=self._previous_outer_upper,
            previous_outer_lower=self._previous_outer_lower,
            current_close=current_close,
            current_middle=self.bands.middle,
            current_inner_upper=self.bands.inner_upper,
            current_inner_lower=self.bands.inner_lower,
            current_outer_upper=self.bands.outer_upper,
            current_outer_lower=self.bands.outer_lower,
        )
        self._previous_open = current_open
        self._previous_close = current_close
        self._previous_middle = self.bands.middle
        self._previous_outer_upper = self.bands.outer_upper
        self._previous_outer_lower = self.bands.outer_lower
        return decisions

    @staticmethod
    def _signals(
        *,
        previous_open: float | None,
        previous_close: float | None,
        previous_middle: float | None,
        previous_outer_upper: float | None,
        previous_outer_lower: float | None,
        current_close: float,
        current_middle: float | None,
        current_inner_upper: float | None,
        current_inner_lower: float | None,
        current_outer_upper: float | None,
        current_outer_lower: float | None,
    ) -> tuple[OrderSide | None, bool, bool]:
        """Return the entry side and both FMZ close conditions for one bar."""
        values = (
            previous_open,
            previous_close,
            previous_middle,
            previous_outer_upper,
            previous_outer_lower,
            current_middle,
            current_inner_upper,
            current_inner_lower,
            current_outer_upper,
            current_outer_lower,
        )
        if any(value is None for value in values):
            return None, False, False

        entry_side = None
        if current_close > current_inner_upper and current_outer_upper > previous_outer_upper:
            entry_side = OrderSide.BUY
        elif current_close < current_inner_lower and current_outer_lower < previous_outer_lower:
            entry_side = OrderSide.SELL

        crossed_below_middle = previous_close >= previous_middle and current_close < current_middle
        crossed_above_middle = previous_close <= previous_middle and current_close > current_middle
        exit_long = (previous_open > current_outer_upper and current_close < current_outer_upper) or crossed_below_middle
        exit_short = (previous_open < current_outer_lower and current_close > current_outer_lower) or crossed_above_middle
        return entry_side, exit_long, exit_short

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bands.reset()
        self._previous_open = None
        self._previous_close = None
        self._previous_middle = None
        self._previous_outer_upper = None
        self._previous_outer_lower = None
        self._deferred_entry = None
        self._exit_pending = False
