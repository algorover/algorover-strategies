from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ohlc4(open_price: float, high: float, low: float, close: float) -> float:
    """Return the four-price average used as the source EMA input."""
    return (open_price + high + low + close) / 4.0


def crossed_above(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left <= previous_right and left > right


def crossed_below(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left >= previous_right and left < right


def source_action(ema_cross: int, close_crossed_above_short_ema: bool) -> tuple[int, bool]:
    """Return the final signed side and whether it uses the source trailing exit.

    The source assigns its close-crossunder variable with a crossover call. Both
    entry blocks therefore react to the same upward price cross. Pine processes
    the short block second, so the final requested side is short and its trailing
    exit is retained. EMA cross entries do not receive a trailing exit.
    """
    if ema_cross < 0:
        return -1, False
    if close_crossed_above_short_ema:
        return -1, True
    if ema_cross > 0:
        return 1, False
    return 0, False


def advance_trailing_stop(
    side: int,
    high: float,
    low: float,
    activation_price: float,
    offset: float,
    active: bool,
    stop_price: float | None,
) -> tuple[bool, float | None, bool]:
    """Advance a tick-distance trailing stop and return active, stop, and exit."""
    if side > 0:
        if not active and high >= activation_price:
            active = True
        if active:
            stop_price = max(stop_price or float("-inf"), high - offset)
            return active, stop_price, low <= stop_price
    else:
        if not active and low <= activation_price:
            active = True
        if active:
            stop_price = min(stop_price or float("inf"), low + offset)
            return active, stop_price, high >= stop_price
    return active, stop_price, False


class Ema920CrossoverConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 20
    trail_points_ticks: PositiveInt = 15
    trail_offset_ticks: PositiveInt = 10
    order_quantity: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30


class Ema920Crossover(Strategy):
    """Trade the source's daily OHLC4 EMA and price crossover signals."""

    def __init__(self, config: Ema920CrossoverConfig) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("short_ema_period must be less than long_ema_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_period))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_period))
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._previous_close: float | None = None
        self._trailing_side = 0
        self._trail_activation: float | None = None
        self._trail_stop: float | None = None
        self._trail_active = False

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
            self._advance_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._exit_if_trailing_stop_touched(bar)
        ema_cross, price_cross = self._advance_signals(bar)
        side, uses_trailing_exit = source_action(ema_cross, price_cross)
        if side == 0 or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side > 0 and is_long) or (side < 0 and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side, bar.close.as_double(), uses_trailing_exit)

    def _advance_signals(self, bar: Bar) -> tuple[int, bool]:
        close = bar.close.as_double()
        ema_input = ohlc4(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._short_ema.update_raw(ema_input)
        self._long_ema.update_raw(ema_input)
        if not (self._short_ema.initialized and self._long_ema.initialized):
            self._previous_close = close
            return 0, False

        short = float(self._short_ema.value)
        long = float(self._long_ema.value)
        ema_cross = 0
        price_cross = False
        if self._previous_short is not None and self._previous_long is not None:
            if crossed_above(self._previous_short, self._previous_long, short, long):
                ema_cross = 1
            elif crossed_below(self._previous_short, self._previous_long, short, long):
                ema_cross = -1
            if self._previous_close is not None:
                price_cross = crossed_above(self._previous_close, self._previous_short, close, short)
        self._previous_short = short
        self._previous_long = long
        self._previous_close = close
        return ema_cross, price_cross

    def _exit_if_trailing_stop_touched(self, bar: Bar) -> None:
        if self._trailing_side == 0 or self._trail_activation is None or self.instrument is None:
            return
        offset = float(self.config.trail_offset_ticks) * self.instrument.price_increment.as_double()
        self._trail_active, self._trail_stop, should_exit = advance_trailing_stop(
            self._trailing_side,
            bar.high.as_double(),
            bar.low.as_double(),
            self._trail_activation,
            offset,
            self._trail_active,
            self._trail_stop,
        )
        if should_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_trailing_stop()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: int, reference_price: float, uses_trailing_exit: bool) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            return
        order_side = OrderSide.BUY if side > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )
        self._clear_trailing_stop()
        if uses_trailing_exit:
            tick_size = self.instrument.price_increment.as_double()
            activation_distance = float(self.config.trail_points_ticks) * tick_size
            self._trailing_side = side
            self._trail_activation = reference_price + side * activation_distance

    def _clear_trailing_stop(self) -> None:
        self._trailing_side = 0
        self._trail_activation = None
        self._trail_stop = None
        self._trail_active = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._previous_short = None
        self._previous_long = None
        self._previous_close = None
        self._clear_trailing_stop()
