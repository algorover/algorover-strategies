from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _DonchianMidpoint:
    """Return the midpoint of the available high-low window.

    Pine's custom extrema functions intentionally use a partial window during
    startup. The deque therefore emits values before reaching its maximum size.
    """

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float:
        self._highs.append(high)
        self._lows.append(low)
        return (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class _KumoTwistSignal:
    """Calculate cloud-line crosses and return ``1``, ``-1``, or ``0``."""

    def __init__(
        self,
        conversion_period: int,
        base_period: int,
        lagging_span_period: int,
        drop_candles: int,
        log_scaling: bool,
    ) -> None:
        self._conversion = _DonchianMidpoint(conversion_period)
        self._base = _DonchianMidpoint(base_period)
        self._span_b = _DonchianMidpoint(lagging_span_period)
        self._drop_candles = drop_candles
        self._log_scaling = log_scaling
        self._seen = 0
        self._previous_difference: float | None = None

    def update(self, high: float, low: float) -> int:
        self._seen += 1
        if self._seen <= self._drop_candles:
            return 0
        if self._log_scaling:
            high = log(high)
            low = log(low)
        conversion = self._conversion.update(high, low)
        base = self._base.update(high, low)
        span_a = (conversion + base) / 2.0
        span_b = self._span_b.update(high, low)
        difference = span_a - span_b
        previous = self._previous_difference
        self._previous_difference = difference
        if previous is None:
            return 0
        if previous <= 0.0 and difference > 0.0:
            return 1
        if previous >= 0.0 and difference < 0.0:
            return -1
        return 0

    def reset(self) -> None:
        self._conversion.reset()
        self._base.reset()
        self._span_b.reset()
        self._seen = 0
        self._previous_difference = None


class IchimokuKumoTwistStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 20
    base_period: PositiveInt = 60
    lagging_span_period: PositiveInt = 120
    drop_candles: int = 1
    order_quantity: PositiveFloat = 1.0
    log_scaling: bool = False
    stop_entry: bool = True
    warmup_days: PositiveInt = 121


class IchimokuKumoTwistStrategy(Strategy):
    """Trade Ichimoku span twists using the FMZ stop-entry semantics.

    A bullish twist places a buy stop one instrument tick above the signal bar.
    A bearish twist places a sell stop one tick below it. An opposing entry
    reverses the existing net position when its trigger is reached.
    """

    def __init__(self, config: IchimokuKumoTwistStrategyConfig) -> None:
        super().__init__(config)
        if config.drop_candles < 0:
            raise ValueError("drop_candles must be non-negative")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _KumoTwistSignal(
            conversion_period=int(config.conversion_period),
            base_period=int(config.base_period),
            lagging_span_period=int(config.lagging_span_period),
            drop_candles=int(config.drop_candles),
            log_scaling=config.log_scaling,
        )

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
            self._advance(data, submit=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._advance(bar, submit=True)

    def _advance(self, bar: Bar, submit: bool) -> None:
        direction = self._signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        )
        if submit and direction != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self._submit_entry(direction, bar)

    def _submit_entry(self, direction: int, bar: Bar) -> None:
        assert self.instrument is not None
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        raw_quantity = self._reversal_quantity(side)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        if not self.config.stop_entry:
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        else:
            tick = self.instrument.price_increment.as_double()
            raw_trigger = (
                bar.high.as_double() + tick
                if side == OrderSide.BUY
                else bar.low.as_double() - tick
            )
            order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(raw_trigger),
            )
        self.submit_order(order)

    def _reversal_quantity(self, side: OrderSide) -> float:
        """Return base size plus an opposite open position for net reversal."""
        quantity = float(self.config.order_quantity)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        for position in positions:
            if (side == OrderSide.BUY and position.is_short) or (
                side == OrderSide.SELL and position.is_long
            ):
                quantity += position.quantity.as_double()
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
