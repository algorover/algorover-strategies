from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DynamicBoxPercentageTrackingConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    risk_per_trade: PositiveFloat = 10000.0
    ma_period: PositiveInt = 50
    up_box_pct: PositiveFloat = 10.0
    down_box_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 105


class DynamicBoxPercentageTrackingStrategy(Strategy):
    """Long-only percentage box tracker ported from FMZ strategy 432966.

    The box starts from the first close. Its upper and lower bounds move by
    their configured percentages when the delayed high or low crosses a bound.
    Entries use the source limit price and fixed-risk quantity. A delayed lower
    bound closes the complete net long position when breached.
    """

    def __init__(self, config: DynamicBoxPercentageTrackingConfig) -> None:
        super().__init__(config)
        if config.down_box_pct >= 100.0:
            raise ValueError("down_box_pct must be less than 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._up_multiplier = 1.0 + float(config.up_box_pct) * 0.01
        self._down_multiplier = 1.0 - float(config.down_box_pct) * 0.01
        self._top: float | None = None
        self._bottom: float | None = None
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=1)
        self._closes: deque[float] = deque(maxlen=int(config.ma_period))
        self._bottoms: deque[float] = deque(maxlen=3)
        self._bars_since_entry = 6

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
                record_only=True,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            record_only=False,
        )
        if signal is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and signal["stop_breached"]:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if signal["enter"] and not self._has_pending():
            self._submit_entry(close=bar.close.as_double(), limit_price=signal["top"])

    def _advance(
        self,
        *,
        high: float,
        low: float,
        close: float,
        record_only: bool,
    ) -> dict[str, float | bool] | None:
        """Advance one bar and return levels plus executable bar signals."""
        previous_close = self._closes[-1] if self._closes else None

        if self._top is None or self._bottom is None:
            self._top = close * self._up_multiplier
            self._bottom = close * self._down_multiplier
        else:
            if len(self._highs) == 2 and self._highs[0] > self._top:
                self._top *= self._up_multiplier
                self._bottom *= self._up_multiplier
            if self._lows and self._lows[-1] < self._bottom:
                self._top *= self._down_multiplier
                self._bottom *= self._down_multiplier

        self._closes.append(close)
        self._bottoms.append(self._bottom)
        moving_average = sum(self._closes) / float(len(self._closes))
        stop_level = self._bottoms[0] if len(self._bottoms) == 3 else None

        self._bars_since_entry = min(self._bars_since_entry + 1, 6)
        ready = len(self._closes) == int(self.config.ma_period)
        enter = (
            not record_only
            and ready
            and previous_close is not None
            and high >= self._top
            and previous_close > moving_average
            and self._bars_since_entry >= 6
        )
        stop_breached = (
            not record_only and stop_level is not None and low <= stop_level
        )

        self._highs.append(high)
        self._lows.append(low)
        return {
            "top": self._top,
            "bottom": self._bottom,
            "moving_average": moving_average,
            "stop_level": stop_level if stop_level is not None else self._bottom,
            "enter": enter,
            "stop_breached": stop_breached,
        }

    def _submit_entry(self, *, close: float, limit_price: float) -> None:
        assert self.instrument is not None
        risk_range = close * abs(self._down_multiplier - 1.0)
        if risk_range <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(
                float(self.config.risk_per_trade) / risk_range,
                round_down=True,
            )
            price = self.instrument.make_price(limit_price)
        except ValueError:
            return

        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=price,
        )
        self.submit_order(order)
        self._bars_since_entry = 0

    def _has_pending(self) -> bool:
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
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._top = None
        self._bottom = None
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._bottoms.clear()
        self._bars_since_entry = 6
