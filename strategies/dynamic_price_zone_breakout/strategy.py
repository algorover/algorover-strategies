from __future__ import annotations

from dataclasses import dataclass

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass
class PriceZoneState:
    """Track the persistent FMZ price ladder and return one signal per bar."""

    step_size: float
    start_value: float | None = None
    upper_level: float | None = None
    lower_level: float | None = None

    def update(self, close: float) -> int:
        """Return 1 for an upper break, -1 for a lower break, or 0 otherwise."""
        if self.start_value is None:
            self.start_value = close
            self.upper_level = close + self.step_size
            self.lower_level = close - self.step_size
            return 0

        assert self.upper_level is not None
        assert self.lower_level is not None
        if close > self.upper_level:
            self.start_value += self.step_size
            self.upper_level = self.start_value + self.step_size
            self.lower_level = self.start_value - self.step_size
            return 1
        if close < self.lower_level:
            self.start_value -= self.step_size
            self.upper_level = self.start_value + self.step_size
            self.lower_level = self.start_value - self.step_size
            return -1
        return 0


class DynamicPriceZoneBreakoutConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    step_size: PositiveFloat = 1000.0
    order_quantity: PositiveFloat = 1.0
    max_pyramiding_entries: PositiveInt = 200


class DynamicPriceZoneBreakout(Strategy):
    """Trade a persistent fixed-step price ladder at completed bar closes.

    The port preserves FMZ strategy 474674 historical-bar behavior. The first
    close anchors the ladder. Each later bar can advance it by exactly one step,
    even after a larger gap. Upper breaks add one long unit and lower breaks add
    one short unit. An opposing break closes the existing side before opening
    the new side, while same-side entries are capped by the source limit.
    """

    def __init__(self, config: DynamicPriceZoneBreakoutConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._zone = PriceZoneState(float(config.step_size))
        self._entry_count = 0
        self._tracked_direction = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.subscribe_bars(self.signal_bar_type)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        direction = self._portfolio_direction()
        if direction == 0:
            self._entry_count = 0
            self._tracked_direction = 0

        signal = self._zone.update(bar.close.as_double())
        if signal == 0 or self._has_pending():
            return

        if direction != 0 and direction != signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_count = 0
            self._tracked_direction = 0

        if self._tracked_direction not in (0, signal):
            self._entry_count = 0
        if self._entry_count >= int(self.config.max_pyramiding_entries):
            return

        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        quantity = self.instrument.make_qty(float(self.config.order_quantity))
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_count += 1
        self._tracked_direction = signal

    def _portfolio_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending(self) -> bool:
        """Return whether this strategy already has an unfinished order."""
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._zone = PriceZoneState(float(self.config.step_size))
        self._entry_count = 0
        self._tracked_direction = 0
