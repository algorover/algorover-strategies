from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-atr-trend"


def selected_source(bar: Bar, use_heikin: bool) -> float:
    """Return the regular close or the Heikin-Ashi close for one bar."""
    close = bar.close.as_double()
    if not use_heikin:
        return close
    return (
        bar.open.as_double()
        + bar.high.as_double()
        + bar.low.as_double()
        + close
    ) / 4.0


def next_ema(previous: float | None, source: float, period: int) -> float:
    """Update an EMA using the Pine seed and recurrence."""
    if previous is None:
        return source
    alpha = 2.0 / (period + 1.0)
    return alpha * source + (1.0 - alpha) * previous


def next_atr_trail(
    *,
    source: float,
    previous_source: float | None,
    previous_trail: float | None,
    loss: float,
) -> float:
    """Update the recursive ATR trail with the source branch ordering."""
    if previous_trail is None:
        return source - loss if source > 0.0 else source + loss
    if source > previous_trail and previous_source is not None and previous_source > previous_trail:
        return max(previous_trail, source - loss)
    if source < previous_trail and previous_source is not None and previous_source < previous_trail:
        return min(previous_trail, source + loss)
    return source - loss if source > previous_trail else source + loss


def filtered_signal(
    *,
    source: float,
    previous_source: float | None,
    trail: float,
    previous_trail: float | None,
    fast_ema: float,
    slow_ema: float,
) -> tuple[bool, bool]:
    """Return the strict source crossover signals after EMA filtering."""
    if previous_source is None or previous_trail is None:
        return False, False
    buy = previous_source < previous_trail and source > trail and fast_ema > slow_ema
    sell = previous_source > previous_trail and source < trail and fast_ema < slow_ema
    return buy, sell


@dataclass(frozen=True)
class ExitState:
    """State needed to emulate the source trailing exit across bars."""

    active: bool = False
    favorable_price: float | None = None


def evaluate_exit(
    *,
    is_long: bool,
    entry_price: float,
    high: float,
    low: float,
    limit_price: float,
    tick_size: float,
    trail_step: float,
    trail_offset: float,
    state: ExitState,
) -> tuple[bool, ExitState]:
    """Evaluate the prior bar's limit and tick-based trailing instructions."""
    if is_long:
        if high >= limit_price:
            return True, state
        active = state.active or high >= entry_price + trail_step * tick_size
        favorable = max(state.favorable_price or high, high)
        next_state = ExitState(active=active, favorable_price=favorable)
        stop_price = favorable - trail_offset * tick_size
        return active and low <= stop_price, next_state

    if low <= limit_price:
        return True, state
    active = state.active or low <= entry_price - trail_step * tick_size
    favorable = min(state.favorable_price or low, low)
    next_state = ExitState(active=active, favorable_price=favorable)
    stop_price = favorable + trail_offset * tick_size
    return active and high >= stop_price, next_state


class DualEmaAtrTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual-EMA filtered ATR trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bandwidth: PositiveFloat = 8.0
    atr_multiplier: PositiveFloat = 1.0
    atr_length: PositiveInt = 20
    ema_fast_length: PositiveInt = 10
    ema_slow_length: PositiveInt = 50
    use_heikin: bool = True
    trail_step: PositiveFloat = 10.0
    trail_offset: PositiveFloat = 10.0
    take_profit_points: PositiveFloat = 100.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23


class DualEmaAtrTrend(Strategy):
    """Trade ATR-trail crossovers only in the direction of the EMA filter.

    The source bandwidth input is retained for configuration compatibility but
    is intentionally unused because the source formula never references it.
    Protective exits are evaluated from completed bar ranges. Their trailing
    activation and offset use instrument ticks, while the limit uses absolute
    price points, matching the distinct Pine strategy arguments.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (the fixed ``trade_size`` is replaced by
    ``order_fraction``). An opposite signal closes reduce-only first and defers
    the new entry to ``on_position_closed``, which opens only when flat with no
    pending orders. The source trailing stop only arms after a favourable move,
    so an added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualEmaAtrTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_length)
        self._previous_source: float | None = None
        self._trail: float | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._position_side: OrderSide | None = None
        self._entry_price: float | None = None
        self._limit_price: float | None = None
        self._exit_state = ExitState()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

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
                self._update_signal(bar)
                return
            is_long = is_short = False
        self._sync_position(bar, is_long=is_long, is_short=is_short)
        if self._protective_exit_triggered(bar, is_long=is_long, is_short=is_short):
            if not self._has_pending():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._update_signal(bar)
            return

        buy, sell, source = self._update_signal(bar)
        if is_long:
            self._limit_price = source + float(self.config.take_profit_points)
        elif is_short:
            self._limit_price = source - float(self.config.take_profit_points)

        if self._has_pending():
            return
        close = bar.close.as_double()
        if buy and not is_long:
            self._reverse_or_enter(OrderSide.BUY, close, in_position=is_short)
        elif sell and not is_short:
            self._reverse_or_enter(OrderSide.SELL, close, in_position=is_long)

    def _reverse_or_enter(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _update_signal(self, bar: Bar) -> tuple[bool, bool, float]:
        """Update all indicators and return ``(buy, sell, source)``."""
        source = selected_source(bar, bool(self.config.use_heikin))
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self._fast_ema = next_ema(self._fast_ema, source, int(self.config.ema_fast_length))
        self._slow_ema = next_ema(self._slow_ema, source, int(self.config.ema_slow_length))

        buy = False
        sell = False
        if self.atr.initialized:
            previous_trail = self._trail
            trail = next_atr_trail(
                source=source,
                previous_source=self._previous_source,
                previous_trail=previous_trail,
                loss=float(self.config.atr_multiplier) * self.atr.value,
            )
            buy, sell = filtered_signal(
                source=source,
                previous_source=self._previous_source,
                trail=trail,
                previous_trail=previous_trail,
                fast_ema=self._fast_ema,
                slow_ema=self._slow_ema,
            )
            self._trail = trail
        self._previous_source = source
        return buy, sell, source

    def _sync_position(self, bar: Bar, *, is_long: bool, is_short: bool) -> None:
        side = OrderSide.BUY if is_long else OrderSide.SELL if is_short else None
        if side is None:
            self._position_side = None
            self._entry_price = None
            self._limit_price = None
            self._exit_state = ExitState()
        elif side != self._position_side:
            self._position_side = side
            self._entry_price = bar.open.as_double()
            self._limit_price = None
            self._exit_state = ExitState()

    def _protective_exit_triggered(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if (
            not (is_long or is_short)
            or self._entry_price is None
            or self._limit_price is None
            or self.instrument is None
        ):
            return False
        triggered, self._exit_state = evaluate_exit(
            is_long=is_long,
            entry_price=self._entry_price,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            limit_price=self._limit_price,
            tick_size=self.instrument.price_increment.as_double(),
            trail_step=float(self.config.trail_step),
            trail_offset=float(self.config.trail_offset),
            state=self._exit_state,
        )
        return triggered

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._order_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _order_quantity(self, price: float):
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
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self._previous_source = None
        self._trail = None
        self._fast_ema = None
        self._slow_ema = None
        self._position_side = None
        self._entry_price = None
        self._limit_price = None
        self._exit_state = ExitState()
