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


def crossover_signals(
    previous_fast: float | None,
    previous_slow: float | None,
    current_fast: float | None,
    current_slow: float | None,
) -> tuple[bool, bool]:
    """Return Pine-compatible upward and downward crossover signals."""
    if None in (previous_fast, previous_slow, current_fast, current_slow):
        return False, False
    assert previous_fast is not None
    assert previous_slow is not None
    assert current_fast is not None
    assert current_slow is not None
    long_signal = current_fast > current_slow and previous_fast <= previous_slow
    short_signal = current_fast < current_slow and previous_fast >= previous_slow
    return long_signal, short_signal


def risk_exit_triggered(
    *,
    is_long: bool,
    entry_price: float,
    price_increment: float,
    high: float,
    low: float,
    previous_extreme: float | None,
    stop_loss_and_take_profit: bool,
    trail_stop: bool,
    buy_stop_loss: float,
    sell_stop_loss: float,
    buy_take_profit: float,
    sell_take_profit: float,
    trail_stop_long: float,
    trail_stop_short: float,
    trail_stop_long_offset: float,
    trail_stop_short_offset: float,
) -> tuple[bool, float]:
    """Return whether the source risk exits were touched and the new trail extreme.

    Fixed levels are fractions of average entry price. Pine trailing offsets
    are tick counts; the source's explicit negative long offset is preserved.
    """
    if is_long:
        extreme = max(entry_price if previous_extreme is None else previous_extreme, high)
        fixed_exit = stop_loss_and_take_profit and (
            low <= entry_price * (1.0 - buy_stop_loss)
            or high >= entry_price * (1.0 + buy_take_profit)
        )
        trailing_exit = (
            trail_stop
            and extreme >= entry_price * trail_stop_long
            and low
            <= extreme - (-entry_price * trail_stop_long_offset * price_increment)
        )
    else:
        extreme = min(entry_price if previous_extreme is None else previous_extreme, low)
        fixed_exit = stop_loss_and_take_profit and (
            high >= entry_price * (1.0 + sell_stop_loss)
            or low <= entry_price * (1.0 - sell_take_profit)
        )
        trailing_exit = (
            trail_stop
            and extreme <= entry_price * trail_stop_short
            and high
            >= extreme + entry_price * trail_stop_short_offset * price_increment
        )
    return fixed_exit or trailing_exit, extreme


class MovingAverageChannelBreakoutConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ moving-average crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 7
    slow_period: PositiveInt = 14
    stop_loss_and_take_profit: bool = True
    trail_stop: bool = True
    buy_stop_loss: PositiveFloat = 0.2
    sell_stop_loss: PositiveFloat = 0.1
    buy_take_profit: PositiveFloat = 0.4
    sell_take_profit: PositiveFloat = 0.2
    trail_stop_long: PositiveFloat = 1.1
    trail_stop_short: PositiveFloat = 0.9
    trail_stop_long_offset: PositiveFloat = 0.05
    trail_stop_short_offset: PositiveFloat = 0.05
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class MovingAverageChannelBreakout(Strategy):
    """Reverse between long and short positions on 7/14-hour SMA crosses.

    Completed one-hour bars drive the crossover. Fixed stop-loss, take-profit,
    and activated trailing-stop levels retain the source formulas and close the
    current position before any later crossover can establish the other side.
    """

    def __init__(self, config: MovingAverageChannelBreakoutConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_closes: deque[float] = deque(maxlen=config.fast_period)
        self._slow_closes: deque[float] = deque(maxlen=config.slow_period)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._risk_side: str | None = None
        self._risk_entry_price: float | None = None
        self._trail_extreme: float | None = None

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
            self._update_averages(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update_averages(bar.close.as_double())
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            if self._risk_exit(bar, is_long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        else:
            self._clear_risk_state()

        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)

    def _update_averages(self, close: float) -> tuple[bool, bool]:
        """Update both SMA windows and return the current cross direction."""
        self._fast_closes.append(close)
        self._slow_closes.append(close)
        current_fast = (
            sum(self._fast_closes) / self.config.fast_period
            if len(self._fast_closes) == self.config.fast_period
            else None
        )
        current_slow = (
            sum(self._slow_closes) / self.config.slow_period
            if len(self._slow_closes) == self.config.slow_period
            else None
        )
        signals = crossover_signals(
            self._previous_fast,
            self._previous_slow,
            current_fast,
            current_slow,
        )
        self._previous_fast = current_fast
        self._previous_slow = current_slow
        return signals

    def _risk_exit(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            self._clear_risk_state()
            return False
        entry_price = float(positions[0].avg_px_open)
        side = "long" if is_long else "short"
        if side != self._risk_side or entry_price != self._risk_entry_price:
            self._risk_side = side
            self._risk_entry_price = entry_price
            self._trail_extreme = entry_price
        should_exit, self._trail_extreme = risk_exit_triggered(
            is_long=is_long,
            entry_price=entry_price,
            price_increment=self.instrument.price_increment.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            previous_extreme=self._trail_extreme,
            stop_loss_and_take_profit=self.config.stop_loss_and_take_profit,
            trail_stop=self.config.trail_stop,
            buy_stop_loss=self.config.buy_stop_loss,
            sell_stop_loss=self.config.sell_stop_loss,
            buy_take_profit=self.config.buy_take_profit,
            sell_take_profit=self.config.sell_take_profit,
            trail_stop_long=self.config.trail_stop_long,
            trail_stop_short=self.config.trail_stop_short,
            trail_stop_long_offset=self.config.trail_stop_long_offset,
            trail_stop_short_offset=self.config.trail_stop_short_offset,
        )
        return should_exit

    def _clear_risk_state(self) -> None:
        self._risk_side = None
        self._risk_entry_price = None
        self._trail_extreme = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size), round_down=True)
        except ValueError:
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
        self._fast_closes.clear()
        self._slow_closes.clear()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_risk_state()
