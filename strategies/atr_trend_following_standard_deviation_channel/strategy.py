from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class SourceState:
    """Hold the recursive Pine series and crossover direction for one bar."""

    close: float
    trailing_stop: float
    position_direction: int


def update_source_state(
    *,
    close: float,
    atr: float,
    atr_multiplier: float,
    previous: SourceState | None,
) -> SourceState:
    """Evaluate the source's recursive ATR stop and intentionally inverted signal."""
    previous_close = None if previous is None else previous.close
    previous_stop = 0.0 if previous is None else previous.trailing_stop
    previous_direction = 0 if previous is None else previous.position_direction
    loss_distance = atr_multiplier * atr

    if previous_close is not None and close > previous_stop and previous_close > previous_stop:
        trailing_stop = max(previous_stop, close - loss_distance)
    elif previous_close is not None and close < previous_stop and previous_close < previous_stop:
        trailing_stop = min(previous_stop, close + loss_distance)
    elif close > previous_stop:
        trailing_stop = close - loss_distance
    else:
        trailing_stop = close + loss_distance

    direction = previous_direction
    if previous_close is not None:
        if previous_close < previous_stop and close > previous_stop:
            direction = -1
        elif previous_close > previous_stop and close < previous_stop:
            direction = 1

    return SourceState(
        close=close,
        trailing_stop=trailing_stop,
        position_direction=direction,
    )


class AtrTrendFollowingStandardDeviationChannelConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the representable defaults of FMZ strategy 437808."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 11
    atr_multiplier: PositiveFloat = 0.5
    warmup_days: PositiveInt = 5


class AtrTrendFollowingStandardDeviationChannel(Strategy):
    """Trade four-hour ATR-stop crosses with the source's original direction."""

    def __init__(self, config: AtrTrendFollowingStandardDeviationChannelConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        # Pine v2 atr uses Wilder smoothing.
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._state: SourceState | None = None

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        previous_direction = 0 if self._state is None else self._state.position_direction
        state = self._update_state(bar)
        if state is None or state.position_direction == previous_direction:
            return
        if self._has_pending_orders():
            return

        desired_side = OrderSide.BUY if state.position_direction == 1 else OrderSide.SELL
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            position = positions[0]
            already_aligned = position.is_long if desired_side == OrderSide.BUY else position.is_short
            if already_aligned:
                return
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(desired_side, bar.close.as_double())

    def _update_state(self, bar: Bar) -> SourceState | None:
        """Update Wilder ATR and the recursive source state from a closed bar."""
        self.atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not self.atr.initialized:
            return None
        self._state = update_source_state(
            close=bar.close.as_double(),
            atr=self.atr.value,
            atr_multiplier=float(self.config.atr_multiplier),
            previous=self._state,
        )
        return self._state

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed entry; reduce-only exits use actual positions."""
        assert self.instrument is not None
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Calculate and validate one exposure-increasing order."""
        assert self.instrument is not None
        current_equity, current_gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-trend-following-standard-deviation-channel",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-trend-following-standard-deviation-channel",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._state = None
