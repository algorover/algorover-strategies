from __future__ import annotations

from datetime import UTC
from datetime import datetime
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


class DirectionalMovementSignalEngine:
    """Reproduce the source directional-movement recurrence and persistent trend."""

    def __init__(self, length: int, limit_percent: float) -> None:
        self.length = length
        self.limit_percent = limit_percent
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.smoothed_true_range = 0.0
        self.smoothed_plus_movement = 0.0
        self.smoothed_minus_movement = 0.0
        self.trend = 0

    def update(self, high: float, low: float, close: float) -> int:
        """Consume one completed bar and return 1, -1, or the retained trend."""
        previous_high = self.previous_high if self.previous_high is not None else 0.0
        previous_low = self.previous_low if self.previous_low is not None else 0.0
        previous_close = self.previous_close if self.previous_close is not None else 0.0

        true_range = max(high - low, abs(high - previous_close), abs(low - previous_close))
        upward_move = high - previous_high
        downward_move = previous_low - low
        plus_movement = max(upward_move, 0.0) if upward_move > downward_move else 0.0
        minus_movement = max(downward_move, 0.0) if downward_move > upward_move else 0.0

        self.smoothed_true_range = (
            self.smoothed_true_range
            - self.smoothed_true_range / self.length
            + true_range
        )
        self.smoothed_plus_movement = (
            self.smoothed_plus_movement
            - self.smoothed_plus_movement / self.length
            + plus_movement
        )
        self.smoothed_minus_movement = (
            self.smoothed_minus_movement
            - self.smoothed_minus_movement / self.length
            + minus_movement
        )
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        if self.smoothed_true_range == 0.0:
            plus_di = 0.0
            minus_di = 0.0
        else:
            plus_di = 100.0 * self.smoothed_plus_movement / self.smoothed_true_range
            minus_di = 100.0 * self.smoothed_minus_movement / self.smoothed_true_range
        if plus_di > minus_di + self.limit_percent:
            self.trend = 1
        elif plus_di < minus_di - self.limit_percent:
            self.trend = -1
        return self.trend


class DirectionalMovementIndexDualDirectionTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based migration of FMZ strategy 435871."""

    instrument_id: InstrumentId
    bar_type: BarType
    di_length: PositiveInt = 14
    limit_percent: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.3
    max_hold_bars: PositiveInt = 30
    enable_long: bool = True
    enable_short: bool = True
    from_year: PositiveInt = 1900
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    warmup_days: PositiveInt = 15


class DirectionalMovementIndexDualDirectionTradingStrategy(Strategy):
    """Trade the retained DI threshold direction on completed daily bars."""

    def __init__(
        self,
        config: DirectionalMovementIndexDualDirectionTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self._exit_pending = False
        if int(config.bar_type.spec.timedelta.total_seconds()) != 24 * 60 * 60:
            raise ValueError("bar_type must use the source daily timeframe")
        self._window_start = datetime(
            config.from_year,
            config.from_month,
            config.from_day,
            tzinfo=UTC,
        )
        self._window_end = datetime(
            config.to_year,
            config.to_month,
            config.to_day,
            23,
            59,
            tzinfo=UTC,
        )
        if self._window_start >= self._window_end:
            raise ValueError("the configured trading window must have a positive duration")
        self.instrument: Instrument | None = None
        self.signals = DirectionalMovementSignalEngine(
            length=config.di_length,
            limit_percent=config.limit_percent,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_signal(bar)
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        flat = self.portfolio.is_flat(self.config.instrument_id)
        self._held_bars = 0 if flat else self._held_bars + 1
        if self._exit_pending or self._held_bars >= self.config.max_hold_bars or bar_time > self._window_end:
            self._exit_pending = True
            self.cancel_all_orders(self.config.instrument_id)
            if not flat:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not self._has_pending_orders():
                self._exit_pending = False
            return
        if bar_time <= self._window_start or direction == 0 or self._has_pending_orders():
            return
        if direction == 1 and not self.config.enable_long:
            return
        if direction == -1 and not self.config.enable_short:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction == 1 and is_long) or (direction == -1 and is_short):
            return
        if is_long or is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(direction, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> int:
        """Update DI state from one completed bar and return the retained direction."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: int, close_price: float) -> None:
        """Size from quote equity and submit the source market entry."""
        quantity = self._qty(close_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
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
                strategy_slug="directional-movement-index-dual-direction-trading-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="directional-movement-index-dual-direction-trading-strategy", instrument_id=str(self.config.instrument_id),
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
        self._held_bars = 0
        self._exit_pending = False
        self.signals = DirectionalMovementSignalEngine(
            length=self.config.di_length,
            limit_percent=self.config.limit_percent,
        )
