from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import capital_fraction_decision, round_order_quantity, validate_order_minimums


@dataclass(frozen=True)
class SourceState:
    """Hold the recursive Pine series and signals for one closed bar."""

    source: float
    trailing_stop: float
    position_direction: int
    stop_level: float
    buy: bool
    sell: bool


def update_source_state(
    *,
    source: float,
    atr: float,
    key_value: float,
    stop_loss_atr_multiple: float,
    previous: SourceState | None,
) -> SourceState:
    """Evaluate the source strategy's recursive series for one closed bar."""
    previous_source = None if previous is None else previous.source
    previous_trailing = 0.0 if previous is None else previous.trailing_stop
    previous_direction = 0 if previous is None else previous.position_direction
    previous_stop_level = 0.0 if previous is None else previous.stop_level
    loss_distance = key_value * atr

    if (
        source > previous_trailing
        and previous_source is not None
        and previous_source > previous_trailing
    ):
        trailing_stop = max(previous_trailing, source - loss_distance)
    elif (
        source < previous_trailing
        and previous_source is not None
        and previous_source < previous_trailing
    ):
        trailing_stop = min(previous_trailing, source + loss_distance)
    elif source > previous_trailing:
        trailing_stop = source - loss_distance
    else:
        trailing_stop = source + loss_distance

    direction = previous_direction
    if previous_source is not None:
        if previous_source < previous_trailing and source > previous_trailing:
            direction = 1
        elif previous_source > previous_trailing and source < previous_trailing:
            direction = -1

    buy = (
        previous_source is not None
        and previous_source <= previous_trailing
        and source > trailing_stop
    )
    sell = (
        previous_source is not None
        and previous_trailing <= previous_source
        and trailing_stop > source
    )
    raw_stop_level = (
        trailing_stop - stop_loss_atr_multiple * atr
        if direction == 1
        else trailing_stop + stop_loss_atr_multiple * atr
    )
    return SourceState(
        source=source,
        trailing_stop=trailing_stop,
        position_direction=direction,
        stop_level=max(raw_stop_level, previous_stop_level),
        buy=buy,
        sell=sell,
    )


class AtrEmaDynamicStopConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the representable defaults of FMZ strategy 452716."""

    instrument_id: InstrumentId
    bar_type: BarType
    key_value: PositiveFloat = 1.0
    atr_period: PositiveInt = 10
    stop_loss_atr_multiple: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1


class AtrEmaDynamicStop(Strategy):
    """Trade one-hour UT-style ATR crossovers with the source stop series."""

    def __init__(self, config: AtrEmaDynamicStopConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        # Pine's ta.atr uses Wilder smoothing.
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._state: SourceState | None = None
        self._stop_order = None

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
        state = self._update_state(bar)
        if state is None:
            return

        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            position = positions[0]
            self._maintain_stop(position.is_long, state.stop_level)
            if (position.is_long and state.sell) or (position.is_short and state.buy):
                side = OrderSide.SELL if position.is_long else OrderSide.BUY
                self._replace_position(side, position.quantity.as_double(), state.stop_level)
            return

        self._stop_order = None
        if self._has_pending_orders():
            return
        if state.buy:
            self._open_position(OrderSide.BUY, state.stop_level)
        elif state.sell:
            self._open_position(OrderSide.SELL, state.stop_level)

    def _update_state(self, bar: Bar) -> SourceState | None:
        """Update Wilder ATR and the recursive source series."""
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        if not self.atr.initialized:
            return None
        self._state = update_source_state(
            source=close,
            atr=self.atr.value,
            key_value=float(self.config.key_value),
            stop_loss_atr_multiple=float(self.config.stop_loss_atr_multiple),
            previous=self._state,
        )
        return self._state

    def _rounded_quantity(self, raw_quantity: float):
        """Return an instrument-rounded quantity or None when it is invalid."""
        assert self.instrument is not None
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def _open_position(self, side: OrderSide, stop_level: float) -> None:
        """Submit the fixed-size source entry and its protective stop."""
        quantity = self._sized_quantity(self.clock.timestamp_ns() and 1.0)
        if quantity is None:
            return
        entry = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(entry)
        self._submit_stop(side == OrderSide.BUY, quantity, stop_level)

    def _sized_quantity(self, price: float):
        assert self.instrument is not None
        try:
            snap = sizing_snapshot(self, price=price)
            d = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=snap.current_equity, current_gross_exposure=snap.current_gross_exposure, reserved_open_order_exposure=snap.reserved_open_order_exposure, max_equivalent_leverage=self.config.max_equivalent_leverage)
            q = round_order_quantity(raw_quantity=d.raw_quantity, rounder=lambda x: self.instrument.make_qty(x, round_down=True))
            validate_order_minimums(quantity=float(q), price=price, contract_multiplier=float(self.instrument.multiplier))
            return q
        except Exception:
            return None

    def _replace_position(self, side: OrderSide, raw_quantity: float, stop_level: float) -> None:
        """Reverse the net position with one market order, as Pine strategy.entry does."""
        quantity = self._rounded_quantity(raw_quantity)
        if quantity is None:
            return
        if self._stop_order is not None and self._stop_order.is_open:
            self.cancel_order(self._stop_order)
        entry = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(entry)
        self._submit_stop(side == OrderSide.BUY, quantity, stop_level)

    def _submit_stop(self, is_long: bool, quantity, stop_level: float) -> None:
        """Submit the active direction's reduce-only stop order."""
        assert self.instrument is not None
        if quantity is None:
            return
        try:
            trigger_price = self.instrument.make_price(stop_level)
        except ValueError:
            return
        side = OrderSide.SELL if is_long else OrderSide.BUY
        self._stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self.submit_order(self._stop_order)

    def _maintain_stop(self, is_long: bool, stop_level: float) -> None:
        """Create or modify the stop so it follows the source's monotonic series."""
        assert self.instrument is not None
        if self._stop_order is None or self._stop_order.is_closed:
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            if positions:
                self._submit_stop(is_long, positions[0].quantity, stop_level)
            return
        try:
            trigger_price = self.instrument.make_price(stop_level)
        except ValueError:
            return
        if self._stop_order.trigger_price != trigger_price:
            self.modify_order(self._stop_order, trigger_price=trigger_price)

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
        self._stop_order = None
