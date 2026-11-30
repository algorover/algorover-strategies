from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRma:
    """Calculate Pine Script's RMA after a full simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the initialized RMA when available."""
        if value is None:
            return self.value
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineAdxr:
    """Maintain the source Pine ADX and lagged ADXR values."""

    def __init__(self, adx_length: int, adxr_length: int) -> None:
        self.true_range = WilderRma(adx_length)
        self.plus_movement = WilderRma(adx_length)
        self.minus_movement = WilderRma(adx_length)
        self.adx = WilderRma(adx_length)
        self.adxr_length = adxr_length
        self.adx_values: deque[float] = deque(maxlen=adxr_length + 1)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the current ADXR after both Wilder and lag windows are ready."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            up = high - self.previous_high  # type: ignore[operator]
            down = self.previous_low - low  # type: ignore[operator]
            plus_dm = up if up > down and up > 0.0 else 0.0
            minus_dm = down if down > up and down > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None

        if smoothed_range == 0.0:
            plus_di = 0.0
            minus_di = 0.0
        else:
            plus_di = 100.0 * smoothed_plus / smoothed_range
            minus_di = 100.0 * smoothed_minus / smoothed_range
        directional_sum = plus_di + minus_di
        dx = 0.0 if directional_sum == 0.0 else 100.0 * abs(plus_di - minus_di) / directional_sum
        adx = self.adx.update(dx)
        if adx is None:
            return None
        self.adx_values.append(adx)
        if len(self.adx_values) < self.adx_values.maxlen:  # type: ignore[arg-type]
            return None
        return (adx + self.adx_values[0]) / 2.0


class SignalEngine:
    """Reproduce the source EMA stance, ADXR stance, and combined signal."""

    def __init__(
        self,
        ema_length: int,
        adx_length: int,
        adxr_length: int,
        signal_low: float,
        signal_high: float,
        reverse: bool,
    ) -> None:
        self.ema_alpha = 2.0 / (ema_length + 1.0)
        self.ema: float | None = None
        self.adxr = PineAdxr(adx_length, adxr_length)
        self.signal_low = signal_low
        self.signal_high = signal_high
        self.reverse = reverse
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.ema_stance = 0
        self.adxr_stance = 0

    def update(self, high: float, low: float, close: float) -> str:
        """Return ``LONG``, ``SHORT``, or ``EXIT`` for one completed source bar."""
        self.ema = close if self.ema is None else self.ema_alpha * close + (1.0 - self.ema_alpha) * self.ema
        if self.previous_close is not None:
            highest = max(high, self.previous_high)  # type: ignore[arg-type]
            lowest = min(low, self.previous_low)  # type: ignore[arg-type]
            selected = lowest if lowest > self.ema or highest < self.ema else highest
            if selected > self.previous_close:
                self.ema_stance = -1
            elif selected < self.previous_close:
                self.ema_stance = 1

        adxr_value = self.adxr.update(high, low, close)
        if adxr_value is not None:
            if adxr_value < self.signal_low:
                self.adxr_stance = 1
            elif adxr_value > self.signal_high:
                self.adxr_stance = -1

        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        signal = self.ema_stance if self.ema_stance == self.adxr_stance else 0
        if self.reverse:
            signal = -signal
        if signal == 1:
            return "LONG"
        if signal == -1:
            return "SHORT"
        return "EXIT"


class DualMovingAverageAdxrTimingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults of FMZ strategy 434458."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adxr_length: PositiveInt = 14
    signal_low: PositiveFloat = 13.0
    signal_high: PositiveFloat = 45.0
    reverse: bool = False
    trade_start_day: PositiveInt = 1
    trade_start_month: PositiveInt = 1
    trade_start_year: PositiveInt = 2005
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class DualMovingAverageAdxrTimingStrategy(Strategy):
    """Bar-based migration of the FMZ EMA and ADXR timing strategy."""

    def __init__(self, config: DualMovingAverageAdxrTimingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 2 * 60 * 60:
            raise ValueError("bar_type must use the source two-hour timeframe")
        if config.signal_low >= config.signal_high:
            raise ValueError("signal_low must be less than signal_high")
        try:
            self.trade_start = datetime(
                config.trade_start_year,
                config.trade_start_month,
                config.trade_start_day,
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError("trade start date is invalid") from exc
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()

    def _new_signal_engine(self) -> SignalEngine:
        """Build a clean source-compatible signal engine from the strategy config."""
        return SignalEngine(
            ema_length=self.config.ema_length,
            adx_length=self.config.adx_length,
            adxr_length=self.config.adxr_length,
            signal_low=self.config.signal_low,
            signal_high=self.config.signal_high,
            reverse=self.config.reverse,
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
        action = self._update_signal(bar)
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        if bar_time <= self.trade_start or self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if action == "EXIT":
            if is_long or is_short:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (action == "LONG" and is_long) or (action == "SHORT" and is_short):
            return
        if is_long or is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_entry(action)

    def _update_signal(self, bar: Bar) -> str:
        """Update all source indicators from one completed bar and return its action."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already owns an active order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, direction: str) -> None:
        """Submit the source default fixed-size market entry."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Quantity below instrument minimum: {self.config.quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
