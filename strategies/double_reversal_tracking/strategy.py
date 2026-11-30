from __future__ import annotations

from datetime import timedelta
from typing import NamedTuple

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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "double-reversal-tracking"


class DoubleReversalTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class ReversalSignals(NamedTuple):
    """Signal flags and the close used for order sizing."""

    enter_long: bool
    close_long: bool
    enter_short: bool
    close_short: bool
    close: float


class DoubleReversalTracking(Strategy):
    """Track outside-bar reversal levels and trade their later breakouts.

    A bearish outside-high bar replaces the tracked high. A later upward
    crossover of that level opens long. A bullish outside-low bar replaces the
    tracked low, and a later downward crossover opens short. Positions close
    when the close returns through their tracked level or the opposite breakout
    occurs. Opposite entries reverse the position, matching Pine pyramiding zero.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. A percent stop from the actual
    average fill (``stop_loss_pct``, checked on completed bars) cancels orders
    and latches reduce-only closes until actually flat, backing up the tracked
    level exits that only fire on bar closes.
    """

    def __init__(self, config: DoubleReversalTrackingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in (0, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._tracked_high = 0.0
        self._tracked_low = 0.0
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return

        if signals.enter_long:
            if is_short:
                self._reverse(OrderSide.BUY, signals.close)
            elif is_long:
                if signals.close_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.BUY, signals.close)
        elif signals.enter_short:
            if is_long:
                self._reverse(OrderSide.SELL, signals.close)
            elif is_short:
                if signals.close_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.SELL, signals.close)
        elif is_long and signals.close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short and signals.close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> ReversalSignals:
        return self._advance_values(
            close=bar.close.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            trade=trade,
        )

    def _advance_values(
        self,
        *,
        close: float,
        high: float,
        low: float,
        trade: bool,
    ) -> ReversalSignals:
        """Advance Pine-style series state using one completed OHLC bar."""

        old_tracked_high = self._tracked_high
        old_tracked_low = self._tracked_low
        bearish_outside_high = (
            self._previous_close is not None
            and self._previous_high is not None
            and close < self._previous_close
            and high > self._previous_high
        )
        bullish_outside_low = (
            self._previous_close is not None
            and self._previous_low is not None
            and close > self._previous_close
            and low < self._previous_low
        )
        if bearish_outside_high:
            self._tracked_high = high
        if bullish_outside_low:
            self._tracked_low = low

        breakout_high = (
            self._previous_high is not None
            and high > self._tracked_high
            and self._previous_high <= old_tracked_high
        )
        breakout_low = (
            self._previous_low is not None
            and low < self._tracked_low
            and self._previous_low >= old_tracked_low
        )
        close_long = close < self._tracked_high or breakout_low
        close_short = close > self._tracked_low or breakout_high

        self._previous_close = close
        self._previous_high = high
        self._previous_low = low
        if not trade:
            return ReversalSignals(False, False, False, False, close)
        return ReversalSignals(
            breakout_high,
            close_long,
            breakout_low,
            close_short,
            close,
        )

    # ------------------------------------------------------------------ events

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float) -> Quantity | None:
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

    # --------------------------------------------------------------- lifecycle

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._previous_high = None
        self._previous_low = None
        self._tracked_high = 0.0
        self._tracked_low = 0.0
        self._pending_reversal = None
        self._exit_pending = False
