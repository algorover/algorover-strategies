from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def update_ema(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-style EMA value, seeded by the first observation."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def modified_rsi_signals(
    previous_modified_rsi: float | None,
    previous_signal_ema: float | None,
    modified_rsi: float,
    signal_ema: float,
) -> tuple[bool, bool]:
    """Return Pine-compatible crossover and crossunder decisions."""
    if previous_modified_rsi is None or previous_signal_ema is None:
        return False, False
    long_signal = modified_rsi > signal_ema and previous_modified_rsi <= previous_signal_ema
    short_signal = modified_rsi < signal_ema and previous_modified_rsi >= previous_signal_ema
    return long_signal, short_signal


class ModifiedRsiTrendFollowingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    price_ema_period: PositiveInt = 13
    rsi_period: PositiveInt = 14
    signal_ema_period: PositiveInt = 5
    fast_ema_period: PositiveInt = 20
    slow_ema_period: PositiveInt = 50
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60


class ModifiedRsiTrendFollowingStrategy(Strategy):
    """Daily bar-close implementation of FMZ strategy 446553."""

    def __init__(self, config: ModifiedRsiTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period < 2 or config.slow_ema_period < 2:
            raise ValueError("fast_ema_period and slow_ema_period must be at least 2")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.price_ema: float | None = None
        self.signal_ema: float | None = None
        self.fast_ema: float | None = None
        self.slow_ema: float | None = None
        self.previous_modified_rsi: float | None = None
        self.previous_signal_ema: float | None = None
        self.position_quantity = 0.0
        self._pending_order_ids: set = set()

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
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._update_signal_state(bar)
        if not self.rsi.initialized or self._pending_order_ids:
            return

        if long_signal:
            self._submit_position_target(self.config.trade_size, "LONG")
        elif short_signal:
            self._submit_position_target(-self.config.trade_size, "SHORT")

    def _update_signal_state(self, bar: Bar) -> tuple[bool, bool]:
        """Return signals for the completed bar after updating indicator state."""
        close = bar.close.as_double()
        self.price_ema = update_ema(self.price_ema, close, self.config.price_ema_period)
        self.fast_ema = update_ema(self.fast_ema, close, self.config.fast_ema_period)
        self.slow_ema = update_ema(self.slow_ema, close, self.config.slow_ema_period)
        self.rsi.update_raw(self.price_ema)

        long_signal = False
        short_signal = False
        if self.rsi.initialized:
            modified_rsi = self.rsi.value * 100.0
            self.signal_ema = update_ema(
                self.signal_ema,
                modified_rsi,
                self.config.signal_ema_period,
            )
            long_signal, short_signal = modified_rsi_signals(
                self.previous_modified_rsi,
                self.previous_signal_ema,
                modified_rsi,
                self.signal_ema,
            )
            self.previous_modified_rsi = modified_rsi
            self.previous_signal_ema = self.signal_ema
        return long_signal, short_signal

    def _submit_position_target(self, target_quantity: float, tag: str) -> None:
        """Submit the market delta required for an entry or reversal."""
        assert self.instrument is not None
        delta = target_quantity - self.position_quantity
        if delta == 0.0:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if delta > 0.0 else OrderSide.SELL,
            quantity=self.instrument.make_qty(abs(delta)),
            tags=[tag],
        )
        self._pending_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Maintain the net position after entry or reversal fills."""
        self._pending_order_ids.discard(event.client_order_id)
        fill_quantity = event.last_qty.as_double()
        signed_fill = fill_quantity if event.order_side == OrderSide.BUY else -fill_quantity
        self.position_quantity += signed_fill

    def on_order_rejected(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.price_ema = None
        self.signal_ema = None
        self.fast_ema = None
        self.slow_ema = None
        self.previous_modified_rsi = None
        self.previous_signal_ema = None
        self.position_quantity = 0.0
        self._pending_order_ids.clear()
