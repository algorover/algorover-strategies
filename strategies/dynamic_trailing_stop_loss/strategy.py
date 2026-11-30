from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def entry_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    close: float,
    trend: float,
) -> bool:
    """Return the FMZ long entry signal for the current closed bar."""
    return crossover(previous_fast, previous_slow, fast, slow) and close > trend


@dataclass
class TrailingStopState:
    """Track the source strategy's close-based long position lifecycle."""

    stop_loss_pct: float
    trail_arm_pct: float
    trail_stop_pct: float
    last_signal: int = 0
    entry_price: float | None = None
    lower_stop: float | None = None
    trail_trigger: float | None = None
    trail_stop: float | None = None
    trail_active: bool = False
    trail_running: bool = False
    previous_close: float | None = None

    def prime(self, close: float) -> None:
        """Seed the preceding close without creating a trading signal."""
        self.previous_close = close

    def update(self, close: float, buy_signal: bool) -> str | None:
        """Consume one closed bar and return ENTER_LONG, EXIT_LONG, or None."""
        previous_close = self.previous_close
        previous_trail_stop = self.trail_stop

        if buy_signal and self.last_signal != 1:
            self.last_signal = 1
            self.entry_price = close
            self.lower_stop = close * (1.0 - self.stop_loss_pct)
            self.trail_trigger = close * (1.0 + self.trail_arm_pct)
            self.trail_stop = self.trail_trigger * (1.0 - self.trail_stop_pct)
            self.trail_active = False
            self.trail_running = True
            self.previous_close = close
            return "ENTER_LONG"

        if (
            self.trail_running
            and not self.trail_active
            and self.entry_price is not None
            and self.trail_trigger is not None
            and previous_close is not None
            and close > self.entry_price * (1.0 + self.trail_arm_pct)
            and crossover(previous_close, self.trail_trigger, close, self.trail_trigger)
        ):
            self.trail_active = True
            self.trail_trigger = close
            self.trail_stop = close * (1.0 - self.trail_stop_pct)

        if self.trail_active and self.trail_trigger is not None and close >= self.trail_trigger:
            self.trail_trigger = close
            self.trail_stop = close * (1.0 - self.trail_stop_pct)

        trailing_exit = (
            self.trail_active
            and previous_close is not None
            and previous_trail_stop is not None
            and self.trail_stop is not None
            and (
                (previous_close >= previous_trail_stop and close < self.trail_stop)
                or (previous_close > self.trail_stop and close < self.trail_stop)
            )
        )
        lower_exit = (
            self.lower_stop is not None
            and previous_close is not None
            and previous_close >= self.lower_stop
            and close < self.lower_stop
        )
        self.previous_close = close

        if (trailing_exit or lower_exit) and self.last_signal != -1:
            self.last_signal = -1
            self.trail_active = False
            self.trail_running = False
            return "EXIT_LONG"
        return None

    def reset(self) -> None:
        """Restore the state used before the first bar."""
        self.last_signal = 0
        self.entry_price = None
        self.lower_stop = None
        self.trail_trigger = None
        self.trail_stop = None
        self.trail_active = False
        self.trail_running = False
        self.previous_close = None


class DynamicTrailingStopLossConfig(StrategyConfig, frozen=True):
    """Configuration for the dynamic trailing stop strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: float = 0.035
    trail_arm_pct: float = 0.0065
    trail_stop_pct: float = 0.003
    fast_ema_length: PositiveInt = 14
    slow_ema_length: PositiveInt = 22
    trend_ema_length: PositiveInt = 200
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9


class DynamicTrailingStopLoss(Strategy):
    """Bar-based migration of FMZ strategy 436984."""

    def __init__(self, config: DynamicTrailingStopLossConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        for name, value in (
            ("stop_loss_pct", config.stop_loss_pct),
            ("trail_arm_pct", config.trail_arm_pct),
            ("trail_stop_pct", config.trail_stop_pct),
        ):
            if value < 0.0 or value >= 1.0:
                raise ValueError(f"{name} must be at least zero and less than one")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_length)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_length)
        self.trend_ema = ExponentialMovingAverage(config.trend_ema_length)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.stop_state = TrailingStopState(
            stop_loss_pct=config.stop_loss_pct,
            trail_arm_pct=config.trail_arm_pct,
            trail_stop_pct=config.trail_stop_pct,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.trend_ema.update_raw(close)
        if not (self.fast_ema.initialized and self.slow_ema.initialized and self.trend_ema.initialized):
            self.stop_state.prime(close)
            return

        fast = self.fast_ema.value
        slow = self.slow_ema.value
        trend = self.trend_ema.value
        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        self.previous_fast = fast
        self.previous_slow = slow
        if not trade or previous_fast is None or previous_slow is None:
            self.stop_state.prime(close)
            return

        buy = entry_signal(previous_fast, previous_slow, fast, slow, close, trend)
        action = self.stop_state.update(close, buy)
        if action is None or self._has_pending_orders():
            return
        if action == "ENTER_LONG":
            self._enter_long()
        elif action == "EXIT_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.trend_ema.reset()
        self.previous_fast = None
        self.previous_slow = None
        self.stop_state.reset()
