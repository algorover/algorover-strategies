from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import floor

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _EntrySignal:
    """Describe one source stop-limit entry as side, trigger, limit, and quantity."""

    side: OrderSide
    trigger_price: float
    limit_price: float
    quantity: int


class EmaTrendFollowingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the numeric inputs from the FMZ Pine source."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    risk_percentage: PositiveFloat = 1.0
    stop_loss_pips: PositiveFloat = 5.0
    take_profit_pips: PositiveFloat = 20.0
    lookback_bars: PositiveInt = 10
    warmup_days: PositiveInt = 50


class EmaTrendFollowingStrategy(Strategy):
    """Submit the source EMA crossover stop-limit entries on completed daily bars."""

    def __init__(self, config: EmaTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.ema = ExponentialMovingAverage(config.ema_length)
        self._highs: deque[float] = deque(maxlen=config.lookback_bars)
        self._lows: deque[float] = deque(maxlen=config.lookback_bars)
        self._previous_close: float | None = None
        self._previous_ema: float | None = None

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
            self._advance(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
                price_increment=self._price_increment(),
                equity=1.0,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            price_increment=self._price_increment(),
            equity=1.0,
        )
        if signal is None:
            return

        # The Pine source uses stop and limit on strategy.entry, so these prices
        # form a stop-limit entry rather than a protective exit bracket.
        quantity = signal.quantity
        if signal.side == OrderSide.BUY and self.portfolio.is_net_short(
            self.config.instrument_id,
        ):
            quantity += 1
        elif signal.side == OrderSide.SELL and self.portfolio.is_net_long(
            self.config.instrument_id,
        ):
            quantity += 1

        self.cancel_all_orders(self.config.instrument_id)
        order = self.order_factory.stop_limit(
            instrument_id=self.config.instrument_id,
            order_side=signal.side,
            quantity=self.instrument.make_qty(float(quantity), round_down=True),
            price=self.instrument.make_price(signal.limit_price),
            trigger_price=self.instrument.make_price(signal.trigger_price),
        )
        self.submit_order(order)

    def _advance(
        self,
        high: float,
        low: float,
        close: float,
        price_increment: float,
        equity: float,
    ) -> _EntrySignal | None:
        """Update source state and return a stop-limit entry description or None."""
        self.ema.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        current_ema = self.ema.value
        ready = self.ema.initialized and len(self._highs) == self.config.lookback_bars

        crossed_above = (
            ready
            and self._previous_close is not None
            and self._previous_ema is not None
            and close > current_ema
            and self._previous_close <= self._previous_ema
        )
        crossed_below = (
            ready
            and self._previous_close is not None
            and self._previous_ema is not None
            and close < current_ema
            and self._previous_close >= self._previous_ema
        )
        self._previous_close = close
        self._previous_ema = current_ema

        if crossed_above:
            trigger = max(self._highs) + self.config.stop_loss_pips * price_increment
            limit = close + self.config.take_profit_pips * price_increment
            quantity = self._source_quantity(equity, close - trigger)
            return _EntrySignal(OrderSide.BUY, trigger, limit, quantity)
        if crossed_below:
            trigger = min(self._lows) - self.config.stop_loss_pips * price_increment
            limit = close - self.config.take_profit_pips * price_increment
            quantity = self._source_quantity(equity, trigger - close)
            return _EntrySignal(OrderSide.SELL, trigger, limit, quantity)
        return None

    def _source_quantity(self, equity: float, distance: float) -> int:
        """Reproduce Pine sizing; source trigger placement makes the minimum one."""
        risk_amount = equity * self.config.risk_percentage / 100.0
        raw_quantity = floor(risk_amount / distance) if distance != 0.0 else 0
        return max(raw_quantity, 1)

    def _price_increment(self) -> float:
        assert self.instrument is not None
        return self.instrument.price_increment.as_double()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._previous_ema = None
