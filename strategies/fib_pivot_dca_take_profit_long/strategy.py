from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


FIB_RATIOS = (-1.0, -0.27, 1.0, 0.21, 0.30, 0.50, 0.62, 0.70, 1.0, 1.27)


def fib_entry_price(high_pivot: float, low_pivot: float, entry_level: int) -> float:
    """Return the selected FMZ Fibonacci level for the current pivot range."""
    if not 1 <= entry_level <= len(FIB_RATIOS):
        raise ValueError("fib_entry_level must be between 1 and 10")
    ratio = FIB_RATIOS[entry_level - 1]
    return low_pivot + (high_pivot - low_pivot) * ratio


def dca_signal_enabled(
    entry: float,
    last_fill: float,
    fill_count: int,
    dca_when_below_pct: float,
    leverage: float,
) -> bool:
    """Return the inverse of the Pine ``filled`` gate for a possible entry."""
    if fill_count <= 0:
        return True
    effective_drawdown = -dca_when_below_pct / leverage
    threshold = last_fill * (1.0 - effective_drawdown / 100.0)
    return entry <= threshold


def crossed_below(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    """Return Pine-compatible crossunder state for two completed samples."""
    return current_a < current_b and previous_a >= previous_b


def crossed_above(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    """Return Pine-compatible crossover state for two completed samples."""
    return current_a > current_b and previous_a <= previous_b


class FibPivotDcaTakeProfitLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    leverage: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 1.0
    dca_when_below_pct: float = -1.0
    fib_entry_level: PositiveInt = 1
    pivot_length: PositiveInt = 60
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 8


class FibPivotDcaTakeProfitLong(Strategy):
    """Long-only rolling-pivot Fibonacci entries with DCA and percent take-profit.

    FMZ strategy 440992 runs on one-hour bars. A pivot becomes available only
    after the rolling highest or lowest remains unchanged for ``pivot_length``
    samples. The last confirmed pivots are carried forward. Entry fill detection
    intentionally uses the Pine script's one-bar-delayed low/level crossunder,
    and every accepted entry submits the source's fixed one-unit market order.
    The position closes when bar high crosses above the leveraged average-entry
    take-profit level. The source has no stop-loss and permits unlimited DCA legs.
    """

    def __init__(self, config: FibPivotDcaTakeProfitLongConfig) -> None:
        super().__init__(config)
        if config.dca_when_below_pct >= 0.0:
            raise ValueError("dca_when_below_pct must be negative")
        if not 1 <= int(config.fib_entry_level) <= 10:
            raise ValueError("fib_entry_level must be between 1 and 10")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.pivot_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._rolling_highs: deque[float] = deque(maxlen=length)
        self._rolling_lows: deque[float] = deque(maxlen=length)
        self._entry_history: deque[float] = deque(maxlen=61)
        self._pair_history: deque[tuple[float, float]] = deque(maxlen=2)
        self._signal_history: deque[bool] = deque(maxlen=1)
        self._high_pivot: float | None = None
        self._low_pivot: float | None = None
        self._fill_count = 0
        self._last_fill = 0.0
        self._previous_high: float | None = None
        self._previous_profit: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        entry = self._update_entry(high, low)
        if entry is None:
            return

        available = (
            len(self._entry_history) == self._entry_history.maxlen
            and self._entry_history[0] != 0.0
        )
        signal = available and dca_signal_enabled(
            entry,
            self._last_fill,
            self._fill_count,
            float(self.config.dca_when_below_pct),
            float(self.config.leverage),
        )
        entry_trigger = (
            len(self._pair_history) == 2
            and bool(self._signal_history)
            and self._signal_history[0]
            and crossed_below(
                self._pair_history[0][0],
                self._pair_history[0][1],
                self._pair_history[1][0],
                self._pair_history[1][1],
            )
        )

        is_long = trade and self.portfolio.is_net_long(self.config.instrument_id)
        if entry_trigger and trade:
            self._submit_entry()
            self._last_fill = entry
            self._fill_count += 1

        if is_long:
            average_entry = self._average_entry()
            if average_entry is not None:
                profit = average_entry * (
                    1.0 + float(self.config.take_profit_pct) / float(self.config.leverage) / 100.0
                )
                if (
                    self._previous_high is not None
                    and self._previous_profit is not None
                    and crossed_above(self._previous_high, self._previous_profit, high, profit)
                ):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_position_state()
                else:
                    self._previous_high = high
                    self._previous_profit = profit
        elif trade:
            self._previous_high = None
            self._previous_profit = None

        self._pair_history.append((low, entry))
        self._signal_history.append(signal)

    def _update_entry(self, high: float, low: float) -> float | None:
        length = int(self.config.pivot_length)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < length:
            return None

        rolling_high = max(self._highs)
        rolling_low = min(self._lows)
        self._rolling_highs.append(rolling_high)
        self._rolling_lows.append(rolling_low)
        if len(self._rolling_highs) == length and len(set(self._rolling_highs)) == 1:
            self._high_pivot = rolling_high
        if len(self._rolling_lows) == length and len(set(self._rolling_lows)) == 1:
            self._low_pivot = rolling_low
        if self._high_pivot is None or self._low_pivot is None:
            return None

        entry = fib_entry_price(self._high_pivot, self._low_pivot, int(self.config.fib_entry_level))
        self._entry_history.append(entry)
        return entry

    def _submit_entry(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _clear_position_state(self) -> None:
        self._fill_count = 0
        self._last_fill = 0.0
        self._previous_high = None
        self._previous_profit = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._rolling_highs.clear()
        self._rolling_lows.clear()
        self._entry_history.clear()
        self._pair_history.clear()
        self._signal_history.clear()
        self._high_pivot = None
        self._low_pivot = None
        self._clear_position_state()
