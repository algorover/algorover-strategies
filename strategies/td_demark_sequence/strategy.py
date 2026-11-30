from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def calculate_td_sequence(closes: Sequence[float], comparison_lag: int, sequence_window: int) -> int:
    """Return the signed trailing comparison run from the source window."""
    required = comparison_lag + sequence_window
    if len(closes) < required:
        return 0

    up_count = 0
    down_count = 0
    start = len(closes) - sequence_window
    for index in range(start, len(closes)):
        if closes[index] > closes[index - comparison_lag]:
            up_count += 1
        else:
            up_count = 0

        if closes[index] < closes[index - comparison_lag]:
            down_count -= 1
        else:
            down_count = 0

    return up_count if up_count > 0 else down_count


class TdDemarkSequenceConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    comparison_lag: PositiveInt = 4
    sequence_window: PositiveInt = 40
    minimum_history: PositiveInt = 100
    entry_level_1: PositiveInt = 9
    entry_level_2: PositiveInt = 13
    entry_level_3: PositiveInt = 22
    exit_level: PositiveInt = 2
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class TdDemarkSequence(Strategy):
    """Trade the FMZ TD sequence thresholds on hourly bars.

    Positive sequences open short units and negative sequences open long units.
    An opposite sequence of two closes the accumulated position.
    """

    def __init__(self, config: TdDemarkSequenceConfig) -> None:
        super().__init__(config)
        required = int(config.comparison_lag) + int(config.sequence_window)
        if int(config.minimum_history) < required:
            raise ValueError("minimum_history must cover comparison_lag plus sequence_window")
        levels = (int(config.entry_level_1), int(config.entry_level_2), int(config.entry_level_3))
        if tuple(sorted(levels)) != levels or len(set(levels)) != len(levels):
            raise ValueError("entry levels must be distinct and strictly increasing")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.minimum_history))
        self._entry_levels = frozenset(levels)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._closes.append(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._closes.append(bar.close.as_double())
        if len(self._closes) < int(self.config.minimum_history) or self._has_pending_orders():
            return

        sequence = calculate_td_sequence(
            tuple(self._closes),
            int(self.config.comparison_lag),
            int(self.config.sequence_window),
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if sequence in self._entry_levels:
            self._submit_entry(OrderSide.SELL)
        elif sequence in {-level for level in self._entry_levels}:
            self._submit_entry(OrderSide.BUY)

        if is_long and sequence >= int(self.config.exit_level):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short and sequence <= -int(self.config.exit_level):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity), round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
