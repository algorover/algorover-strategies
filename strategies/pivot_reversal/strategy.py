from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class PivotReversalSignal:
    """Describe confirmed pivots and armed stop-entry levels after one bar."""

    pivot_high: float | None
    pivot_low: float | None
    long_trigger: float | None
    short_trigger: float | None


class PivotReversalSignalState:
    """Confirm Pine-style pivots and retain each entry trigger until crossed."""

    def __init__(self, left_bars: int = 4, right_bars: int = 2) -> None:
        if left_bars <= 0:
            raise ValueError("left_bars must be positive")
        if right_bars <= 0:
            raise ValueError("right_bars must be positive")
        self.left_bars = left_bars
        self.right_bars = right_bars
        self._window_size = left_bars + right_bars + 1
        self.reset()

    def reset(self) -> None:
        self._highs: deque[float] = deque(maxlen=self._window_size)
        self._lows: deque[float] = deque(maxlen=self._window_size)
        self._long_level: float | None = None
        self._short_level: float | None = None

    def update(self, high: float, low: float, tick_size: float) -> PivotReversalSignal:
        """Process a completed bar and return the levels active for the next bar."""
        if tick_size <= 0.0:
            raise ValueError("tick_size must be positive")

        # Existing stop entries cease to be armed once their price is crossed.
        if self._long_level is not None and high >= self._long_level:
            self._long_level = None
        if self._short_level is not None and low <= self._short_level:
            self._short_level = None

        self._highs.append(high)
        self._lows.append(low)
        pivot_high = self._confirmed_pivot(self._highs, high_pivot=True)
        pivot_low = self._confirmed_pivot(self._lows, high_pivot=False)
        if pivot_high is not None:
            self._long_level = pivot_high + tick_size
        if pivot_low is not None:
            self._short_level = pivot_low - tick_size

        return PivotReversalSignal(
            pivot_high=pivot_high,
            pivot_low=pivot_low,
            long_trigger=self._long_level,
            short_trigger=self._short_level,
        )

    def _confirmed_pivot(
        self,
        values: deque[float],
        *,
        high_pivot: bool,
    ) -> float | None:
        if len(values) < self._window_size:
            return None
        candidate_index = self.left_bars
        candidate = values[candidate_index]
        left = list(values)[:candidate_index]
        right = list(values)[candidate_index + 1 :]
        if high_pivot:
            return candidate if all(candidate > value for value in left + right) else None
        return candidate if all(candidate < value for value in left + right) else None


class PivotReversalConfig(StrategyConfig, frozen=True):
    """Configuration for the daily pivot reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 4
    right_bars: PositiveInt = 2
    notional_fraction: PositiveFloat = 0.95
    warmup_days: PositiveInt = 7


class PivotReversal(Strategy):
    """Place bidirectional stop entries beyond newly confirmed pivot levels."""

    def __init__(self, config: PivotReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_state = PivotReversalSignalState(
            left_bars=config.left_bars,
            right_bars=config.right_bars,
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

        signal = self._update_signal(bar)
        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return

        # Refreshing each completed bar keeps reversal quantities aligned with the net position.
        self.cancel_all_orders(self.config.instrument_id)
        if signal.long_trigger is not None:
            self._submit_stop_entry(OrderSide.BUY, signal.long_trigger)
        if signal.short_trigger is not None:
            self._submit_stop_entry(OrderSide.SELL, signal.short_trigger)

    def _update_signal(self, bar: Bar) -> PivotReversalSignal:
        assert self.instrument is not None
        return self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            tick_size=self.instrument.price_increment.as_double(),
        )

    def _submit_stop_entry(self, side: OrderSide, trigger: float) -> None:
        assert self.instrument is not None
        quantity = self._entry_quantity(side, trigger)
        if quantity is None:
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(trigger),
        )
        self.submit_order(order)

    def _entry_quantity(self, side: OrderSide, price: float):
        """Return target exposure plus any opposite exposure needed for reversal."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.settlement_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
            return None

        multiplier = float(self.instrument.multiplier)
        raw_quantity = (
            balance.as_double()
            * self.config.notional_fraction
            / (price * multiplier)
        )
        if side == OrderSide.BUY and self.portfolio.is_net_short(self.config.instrument_id):
            raw_quantity += self._open_quantity()
        elif side == OrderSide.SELL and self.portfolio.is_net_long(self.config.instrument_id):
            raw_quantity += self._open_quantity()
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {raw_quantity}")
            return None

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
