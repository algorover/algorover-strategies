from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class SequentialSignal:
    """Return the completed setup and exit signals for one closed bar."""

    count: int | None
    upward: bool
    downward: bool
    long_entry: bool
    short_entry: bool
    long_exit: bool
    short_exit: bool
    upper_resistance: float | None
    lower_support: float | None


class SequentialState:
    """Track Pine series state for the aggressive seven-count setup."""

    def __init__(self) -> None:
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._previous_hlc3: float | None = None
        self._previous_direction: str | None = None
        self._previous_count: int | None = None
        self._previous_close: float | None = None
        self._previous_upper_resistance: float | None = None
        self._previous_lower_support: float | None = None
        self.upper_resistance: float | None = None
        self.lower_support: float | None = None

    @staticmethod
    def _stabilized_level(candidate: float, previous: float | None) -> float:
        """Keep the prior level when a new setup level is within 0.42 percent."""
        if previous is not None and previous * 0.9958 <= candidate <= previous * 1.0042:
            return previous
        return candidate

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        include_sr_crosses: bool,
    ) -> SequentialSignal:
        """Consume one closed bar and return Pine-compatible signals."""
        upward = len(self._highs) >= 2 and high > self._highs[-2]
        downward = len(self._lows) >= 2 and low < self._lows[-2]

        # Pine gives the upward branch priority when an outside bar satisfies both tests.
        direction = "up" if upward else "down" if downward else None
        if direction is None:
            count = None
        elif direction == self._previous_direction and self._previous_count is not None:
            count = 1 if self._previous_count == 7 else self._previous_count + 1
        else:
            count = 1

        hlc3 = (high + low + close) / 3.0
        if count == 7 and self._previous_hlc3 is not None:
            candidate = (hlc3 + self._previous_hlc3) / 2.0
            if upward:
                self.upper_resistance = self._stabilized_level(
                    candidate,
                    self._previous_upper_resistance,
                )
            if downward:
                self.lower_support = self._stabilized_level(
                    candidate,
                    self._previous_lower_support,
                )

        long_entry = count == 7 and downward
        short_entry = count == 7 and upward
        crossed_below_support = (
            self.lower_support is not None
            and self._previous_lower_support is not None
            and self._previous_close is not None
            and close < self.lower_support
            and self._previous_close >= self._previous_lower_support
        )
        crossed_above_resistance = (
            self.upper_resistance is not None
            and self._previous_upper_resistance is not None
            and self._previous_close is not None
            and close > self.upper_resistance
            and self._previous_close <= self._previous_upper_resistance
        )
        long_exit = (
            (include_sr_crosses and crossed_below_support)
            or (count == 5 and upward)
            or short_entry
        )
        short_exit = (
            (include_sr_crosses and crossed_above_resistance)
            or (count == 5 and downward)
            or long_entry
        )

        signal = SequentialSignal(
            count=count,
            upward=upward,
            downward=downward,
            long_entry=long_entry,
            short_entry=short_entry,
            long_exit=long_exit,
            short_exit=short_exit,
            upper_resistance=self.upper_resistance,
            lower_support=self.lower_support,
        )
        self._highs = (self._highs + [high])[-2:]
        self._lows = (self._lows + [low])[-2:]
        self._previous_hlc3 = hlc3
        self._previous_direction = direction
        self._previous_count = count
        self._previous_close = close
        self._previous_upper_resistance = self.upper_resistance
        self._previous_lower_support = self.lower_support
        return signal

    def reset(self) -> None:
        """Clear all series state."""
        self.__init__()


class DynamicTrendTrackingReversalConfig(StrategyConfig, frozen=True):
    """Configuration for FMZ strategy 438948."""

    instrument_id: InstrumentId
    bar_type: BarType
    include_sr_crosses: bool = True
    show_count_1_to_4: bool = True
    trade_size: PositiveInt = 1
    warmup_days: PositiveInt = 1


class DynamicTrendTrackingReversal(Strategy):
    """Trade counter-trend reversals from a seven-bar sequential setup."""

    def __init__(self, config: DynamicTrendTrackingReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = SequentialState()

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

        signal = self._update_signal(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        position = positions[0] if positions else None

        # Both entries can occur on an outside bar; the source closes both sides on that bar.
        if signal.long_entry and signal.short_entry:
            if position is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if position is not None:
            should_exit = (position.is_long and signal.long_exit) or (
                position.is_short and signal.short_exit
            )
            if should_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if signal.long_entry:
                    self._submit_entry(OrderSide.BUY)
                elif signal.short_entry:
                    self._submit_entry(OrderSide.SELL)
                return

        if self._has_pending_orders():
            return
        if signal.long_entry and (position is None or position.is_short):
            self._submit_entry(OrderSide.BUY)
        elif signal.short_entry and (position is None or position.is_long):
            self._submit_entry(OrderSide.SELL)

    def _update_signal(self, bar: Bar) -> SequentialSignal:
        """Convert a bar into the source setup and exit signals."""
        return self._state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            include_sr_crosses=self.config.include_sr_crosses,
        )

    def _submit_entry(self, side: OrderSide) -> None:
        """Submit the source strategy's fixed one-unit market entry."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(int(self.config.trade_size))
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        except ValueError:
            return
        self.submit_order(order)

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
        self._state.reset()
