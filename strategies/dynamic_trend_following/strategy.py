from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-trend-following"


class _PineSupertrend:
    """Reproduce the source Pine bands, Wilder ATR, and trend transitions."""

    def __init__(self, atr_period: int, atr_multiplier: float) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.up: float | None = None
        self.dn: float | None = None
        self.trend = 1

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[int, float, float, bool] | None:
        """Return ``(trend, up, dn, changed)`` after the ATR seed is ready."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )

        prior_close = self.previous_close
        prior_up = self.up
        prior_dn = self.dn
        prior_trend = self.trend
        self.previous_close = close

        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (
                self.atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        middle = (high + low) / 2.0
        up = middle - self.atr_multiplier * self.atr
        dn = middle + self.atr_multiplier * self.atr
        if prior_close is not None and prior_up is not None and prior_dn is not None:
            if prior_close > prior_up:
                up = max(up, prior_up)
            if prior_close < prior_dn:
                dn = min(dn, prior_dn)

            if prior_trend == -1 and close > prior_dn:
                self.trend = 1
            elif prior_trend == 1 and close < prior_up:
                self.trend = -1

        self.up = up
        self.dn = dn
        return self.trend, up, dn, self.trend != prior_trend

    def reset(self) -> None:
        self.__init__(self.atr_period, self.atr_multiplier)


class DynamicTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    stop_offset_ticks: PositiveInt = 50
    trailing_offset_ticks: PositiveInt = 10
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicTrendFollowing(Strategy):
    """Flip with the source Supertrend and maintain its two stop levels.

    FMZ 453280 uses one-hour bars, Wilder ATR, and close-confirmed Supertrend
    reversals. Pine stop entries lie beyond an already crossed band and therefore
    activate immediately; this port submits the equivalent market entry. The two
    source exits are evaluated from bar OHLC using levels established on the prior
    completed bar, which preserves bar-based stop semantics without tick replay.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip closes reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with no pending orders. A stop breach
    latches an exit (cancel open orders, keep closing reduce-only) until flat with
    nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    exit latch.
    """

    def __init__(self, config: DynamicTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_offset_ticks < 1 or config.trailing_offset_ticks < 1:
            raise ValueError("stop_offset_ticks and trailing_offset_ticks must be at least 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = _PineSupertrend(
            int(config.atr_period),
            float(config.atr_multiplier),
        )
        self._long_initial_stop: float | None = None
        self._short_initial_stop: float | None = None
        self._long_trail_stop: float | None = None
        self._short_trail_stop: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        update = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if update is None or self._has_pending():
            return

        buy, sell, up, dn = update
        if in_position and self._position_average() is None:
            # Net position without a strategy position record: exit rather than hold.
            self._latch_exit(True)
            return
        stopped = self._stop_hit(bar, is_long=is_long, is_short=is_short)
        if stopped:
            self._latch_exit(True)
            return

        close = bar.close.as_double()
        if buy and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, closing=is_short)
            self._long_initial_stop = up - self._stop_offset()
        elif sell and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, closing=is_long)
            self._short_initial_stop = dn + self._stop_offset()

        self._update_stops(bar, up=up, dn=dn, is_long=is_long, is_short=is_short)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _flip_or_enter(self, side: OrderSide, price: float, *, closing: bool) -> None:
        if closing:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float] | None:
        result = self._supertrend.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if result is None:
            return None
        trend, up, dn, changed = result
        if not trade:
            return None
        return changed and trend == 1, changed and trend == -1, up, dn

    def _stop_hit(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if is_long:
            levels = [
                level
                for level in (self._long_initial_stop, self._long_trail_stop)
                if level is not None
            ]
            return bool(levels) and bar.low.as_double() <= max(levels)
        if is_short:
            levels = [
                level
                for level in (self._short_initial_stop, self._short_trail_stop)
                if level is not None
            ]
            return bool(levels) and bar.high.as_double() >= min(levels)
        return False

    def _update_stops(
        self,
        bar: Bar,
        *,
        up: float,
        dn: float,
        is_long: bool,
        is_short: bool,
    ) -> None:
        if is_long:
            self._long_initial_stop = up - self._stop_offset()
            average = self._position_average()
            if average is not None and (
                self._long_trail_stop is None
                or bar.close.as_double() > average + self._trailing_offset()
            ):
                self._long_trail_stop = bar.high.as_double() - self._trailing_offset()
        elif is_short:
            self._short_initial_stop = dn + self._stop_offset()
            average = self._position_average()
            if average is not None and (
                self._short_trail_stop is None
                or bar.close.as_double() < average - self._trailing_offset()
            ):
                self._short_trail_stop = bar.low.as_double() + self._trailing_offset()

    def _position_average(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        average = float(positions[0].avg_px_open)
        return average if average > 0.0 else None

    def _stop_offset(self) -> float:
        assert self.instrument is not None
        return self.instrument.price_increment.as_double() * int(
            self.config.stop_offset_ticks,
        )

    def _trailing_offset(self) -> float:
        assert self.instrument is not None
        return self.instrument.price_increment.as_double() * int(
            self.config.trailing_offset_ticks,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._supertrend.reset()
        self._long_initial_stop = None
        self._short_initial_stop = None
        self._long_trail_stop = None
        self._short_trail_stop = None
        self._exit_pending = False
        self._deferred_entry = None
