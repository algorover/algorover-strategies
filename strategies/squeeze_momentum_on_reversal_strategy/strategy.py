from __future__ import annotations

from collections import deque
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


def pine_linear_regression(values: list[float]) -> float:
    """Return Pine linreg at the newest point with an offset of zero."""
    if not values:
        raise ValueError("values must not be empty")
    count = len(values)
    x_mean = (count - 1) / 2.0
    y_mean = sum(values) / count
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    if denominator == 0.0:
        return values[-1]
    slope = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(values)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (count - 1)


def reversal_signal(
    previous_momentum: float | None,
    momentum: float,
    strength: float,
) -> OrderSide | None:
    """Map the source momentum reversal conditions to an entry side."""
    if previous_momentum is None:
        return None
    if momentum < -strength and momentum > previous_momentum:
        return OrderSide.BUY
    if momentum > strength and momentum < previous_momentum:
        return OrderSide.SELL
    return None


class SqueezeMomentumOnReversalStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving every representable FMZ input."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    reversal_strength: PositiveFloat = 0.0018
    use_true_range: bool = True
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 40


class SqueezeMomentumOnReversalStrategy(Strategy):
    """Bar-based port of the FMZ momentum reversal strategy.

    The FMZ source calculates BB and KC values for plots, but its entries only
    use the linear-regression momentum. Their inputs remain in the config for
    source compatibility and intentionally do not filter trades. The source
    defines neither a stop-loss nor a take-profit.
    """

    def __init__(self, config: SqueezeMomentumOnReversalStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=config.kc_length)
        self._lows: deque[float] = deque(maxlen=config.kc_length)
        self._closes: deque[float] = deque(maxlen=config.kc_length)
        self._raw_momentum: deque[float] = deque(maxlen=config.kc_length)
        self._previous_momentum: float | None = None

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
            momentum = self._update_momentum(data)
            if momentum is not None:
                self._previous_momentum = momentum

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        momentum = self._update_momentum(bar)
        if momentum is None:
            return
        side = reversal_signal(
            self._previous_momentum,
            momentum,
            float(self.config.reversal_strength),
        )
        self._previous_momentum = momentum
        if side is None or self._has_pending_orders():
            return
        self._apply_entry(side)

    def _update_momentum(self, bar: Bar) -> float | None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        close = bar.close.as_double()
        self._closes.append(close)
        if len(self._closes) < self.config.kc_length:
            return None

        highest = max(self._highs)
        lowest = min(self._lows)
        close_average = sum(self._closes) / self.config.kc_length
        center = ((highest + lowest) / 2.0 + close_average) / 2.0
        self._raw_momentum.append(close - center)
        if len(self._raw_momentum) < self.config.kc_length:
            return None
        return pine_linear_regression(list(self._raw_momentum))

    def _has_pending_orders(self) -> bool:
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

    def _apply_entry(self, side: OrderSide) -> None:
        """Enter or reverse as Pine strategy.entry does with no pyramiding."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        ):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side)

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            self.log.warning(
                f"Configured quantity is invalid for the instrument: "
                f"{self.config.order_quantity}"
            )
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_momentum.clear()
        self._previous_momentum = None
