from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import ceil
from math import floor

from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class KDDualDirectionTrackingConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ KD dual-direction tracking strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    max_position: PositiveInt = 20
    min_position: int = -10
    kd_period: PositiveInt = 9
    warmup_days: PositiveInt = 30


class KDDualDirectionTracking(Strategy):
    """Track the FMZ KD state and move one unit toward its target per bar.

    The source uses raw stochastic values followed by a recursive 2/3 and 1/3
    smoothing step. Its 0.33 state increments are converted into signed target
    positions, while each bar may submit only one unit in the target direction.
    """

    def __init__(self, config: KDDualDirectionTrackingConfig) -> None:
        super().__init__(config)
        if config.min_position >= 0:
            raise ValueError("min_position must be negative")
        if config.kd_period < 2:
            raise ValueError("kd_period must be at least 2")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=config.kd_period)
        self._lows: deque[float] = deque(maxlen=config.kd_period)
        self._bar_index = -1
        self._k: float | None = None
        self._previous_k: float | None = None
        self._direction = 0
        self._position_state = 0.0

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
            self._advance_signal(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        target = self._advance_signal(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if self._has_pending_orders():
            return

        current = float(self.portfolio.net_position(self.config.instrument_id))
        if target > current:
            self._submit_unit_order(OrderSide.BUY)
        elif target < current:
            self._submit_unit_order(OrderSide.SELL)

    def _advance_signal(self, high: float, low: float, close: float) -> int:
        """Update the Pine-compatible state and return the signed target units."""
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)

        highest = max(self._highs)
        lowest = min(self._lows)
        spread = highest - lowest
        rsv = 0.0 if spread == 0.0 else 100.0 * (close - lowest) / spread

        previous_k = self._k
        previous_direction = self._direction
        if self._bar_index <= self.config.kd_period or previous_k is None:
            current_k = rsv
            self._direction = 0
            self._position_state = 0.0
        else:
            current_k = previous_k * 2.0 / 3.0 + rsv / 3.0

        crossed_below_middle = (
            previous_k is not None and previous_k >= 50.0 and current_k < 50.0
        )
        crossed_above_middle = (
            previous_k is not None and previous_k <= 50.0 and current_k > 50.0
        )

        if (
            self._direction == 1
            and crossed_below_middle
            and 0.0 <= self._position_state < 0.66
        ):
            self._position_state += 0.33
        if (
            self._direction == -1
            and crossed_above_middle
            and -0.66 < self._position_state <= 0.0
        ):
            self._position_state -= 0.33

        if current_k >= 80.0:
            self._direction = 1
        if current_k <= 20.0:
            self._direction = -1

        if self._direction == -1 and previous_direction == 1:
            self._position_state += 0.33
        if self._direction == 1 and previous_direction == -1:
            self._position_state -= 0.33

        if (
            self._direction == 1
            and crossed_below_middle
            and self._position_state <= 0.0
        ):
            self._position_state = 0.33
        if (
            self._direction == -1
            and crossed_below_middle
            and self._position_state >= 0.0
        ):
            self._position_state = -0.33

        self._previous_k = previous_k
        self._k = current_k
        if self._position_state > 0.0:
            return self._pine_round(self._position_state * self.config.max_position)
        if self._position_state < 0.0:
            return self._pine_round(
                abs(self._position_state) * self.config.min_position
            )
        return 0

    @staticmethod
    def _pine_round(value: float) -> int:
        """Round halves away from zero, matching Pine v4 integer targets."""
        return floor(value + 0.5) if value >= 0.0 else ceil(value - 0.5)

    def _has_pending_orders(self) -> bool:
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

    def _submit_unit_order(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(1.0)
        except ValueError:
            self.log.error("Instrument cannot represent the source unit order size")
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._bar_index = -1
        self._k = None
        self._previous_k = None
        self._direction = 0
        self._position_state = 0.0
