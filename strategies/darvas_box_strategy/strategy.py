from __future__ import annotations

from collections import deque
from datetime import timedelta
from enum import Enum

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


class DarvasBoxStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily Darvas box strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    box_length: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.32
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 20


class _Signal(Enum):
    LONG = "long"
    SHORT = "short"


class _DarvasBoxState:
    """Track Pine-compatible box levels and close-crossing signals."""

    def __init__(self, box_length: int) -> None:
        if box_length < 3:
            raise ValueError("box_length must be at least 3")
        self.box_length = box_length
        self._highs: deque[float] = deque(maxlen=box_length + 1)
        self._lows: deque[float] = deque(maxlen=box_length)
        self._last_new_high: float | None = None
        self._bars_since_new_high: int | None = None
        self.top: float | None = None
        self.bottom: float | None = None
        self._previous_close: float | None = None
        self._previous_top: float | None = None
        self._previous_bottom: float | None = None

    def update(self, high: float, low: float, close: float) -> _Signal | None:
        """Consume one completed daily bar and return its crossing signal, if any."""
        prior_highs = list(self._highs)[-self.box_length :]
        new_high = bool(prior_highs) and high > max(prior_highs)

        self._highs.append(high)
        self._lows.append(low)
        if new_high:
            self._last_new_high = high
            self._bars_since_new_high = 0
        elif self._bars_since_new_high is not None:
            self._bars_since_new_high += 1

        highs = list(self._highs)
        k2_window = highs[-(self.box_length - 1) :]
        k3_window = highs[-(self.box_length - 2) :]
        box_confirmed = (
            self._bars_since_new_high == self.box_length - 2
            and len(k2_window) == self.box_length - 1
            and len(k3_window) == self.box_length - 2
            and max(k3_window) < max(k2_window)
            and self._last_new_high is not None
            and len(self._lows) == self.box_length
        )
        if box_confirmed:
            self.top = self._last_new_high
            self.bottom = min(self._lows)

        signal = self._crossing_signal(close)
        self._previous_close = close
        self._previous_top = self.top
        self._previous_bottom = self.bottom
        return signal

    def _crossing_signal(self, close: float) -> _Signal | None:
        """Return the same strict crossover or crossunder used by PineScript."""
        if (
            self.top is not None
            and self._previous_top is not None
            and self._previous_close is not None
            and close > self.top
            and self._previous_close <= self._previous_top
        ):
            return _Signal.LONG
        if (
            self.bottom is not None
            and self._previous_bottom is not None
            and self._previous_close is not None
            and close < self.bottom
            and self._previous_close >= self._previous_bottom
        ):
            return _Signal.SHORT
        return None


class DarvasBoxStrategy(Strategy):
    """Trade daily close crossings of confirmed Darvas box boundaries."""

    def __init__(self, config: DarvasBoxStrategyConfig) -> None:
        super().__init__(config)
        self._held_bars = 0
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._state = _DarvasBoxState(config.box_length)
        requested_signal_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )
        if config.bar_type.spec.timedelta == requested_signal_bar_type.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested_signal_bar_type
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._update_state(bar)
        if self._holding_limit_reached():
            return
        if signal is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        if signal is _Signal.LONG:
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, bar.close.as_double())
        elif not self.portfolio.is_net_short(self.config.instrument_id):
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _update_state(self, bar: Bar) -> _Signal | None:
        """Update the daily state and return a directional crossing signal."""
        return self._state.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one market order, including open opposite size for reversal."""
        assert self.instrument is not None
        closing_quantity = 0.0
        reversing = (
            side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id)
        )
        if reversing:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            closing_quantity = sum(position.quantity.as_double() for position in positions)

        quantity = self._qty(price, closing_quantity=closing_quantity)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, closing_quantity: float = 0.0):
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
            target_quantity = float(quantity)
            if closing_quantity:
                quantity = round_order_quantity(
                    raw_quantity=target_quantity + closing_quantity,
                    rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
                )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="darvas-box-strategy", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="darvas-box-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": float(quantity) * price * float(self.instrument.multiplier),
                     "target_actual_notional": minimums.actual_notional,
                     "target_quantity": target_quantity, "closing_quantity": closing_quantity,
                     "submitted_notional": float(quantity) * price * float(self.instrument.multiplier)},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._state = _DarvasBoxState(self.config.box_length)
