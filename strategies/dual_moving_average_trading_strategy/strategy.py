from __future__ import annotations

from datetime import UTC, datetime, timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _DoubleEma:
    """Calculate the source expression ``ema(ema(price, length), length)``."""

    def __init__(self, length: int) -> None:
        self._first = ExponentialMovingAverage(length)
        self._second = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        """Update both stages and return the second EMA when it is ready."""
        self._first.update_raw(price)
        self._second.update_raw(self._first.value)
        if not self._first.initialized or not self._second.initialized:
            return None
        return float(self._second.value)

    def reset(self) -> None:
        self._first.reset()
        self._second.reset()


def _trend_state(price: float, short_average: float, long_average: float) -> int:
    """Return 1 for the source bull state, -1 for bear, or 0 for neutral."""
    if price > short_average and short_average > long_average:
        return 1
    if price < short_average and short_average < long_average:
        return -1
    return 0


def _entry_signal(previous_state: int, state: int, in_session: bool) -> int:
    """Return a new trend direction only when it starts inside the session."""
    if not in_session:
        return 0
    if state == 1 and previous_state != 1:
        return 1
    if state == -1 and previous_state != -1:
        return -1
    return 0


def _is_entry_session(ts_event: int) -> bool:
    """Match the FMZ Binance session from 04:00 inclusive to 15:00 UTC."""
    event_time = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=UTC)
    minute_of_day = event_time.hour * 60 + event_time.minute
    return 4 * 60 <= minute_of_day < 15 * 60


class DualMovingAverageTradingStrategyConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_length: PositiveInt = 5
    long_length: PositiveInt = 21
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 7


class DualMovingAverageTradingStrategy(Strategy):
    """Trade the FMZ double-EMA trend transitions from hourly bar opens.

    Entries are allowed only during the source session. An opposite trend
    closes an existing position at any time, but reversal entry still requires
    the opposite trend to begin inside the session. The source defines no
    stop-loss or take-profit.
    """

    def __init__(self, config: DualMovingAverageTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.short_length >= config.long_length:
            raise ValueError("short_length must be less than long_length")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_average = _DoubleEma(int(config.short_length))
        self._long_average = _DoubleEma(int(config.long_length))
        self._previous_state = 0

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_state = self._previous_state
        state, ready = self._update_state(bar)
        if not ready or self._has_pending_orders():
            return

        entry_signal = _entry_signal(
            previous_state,
            state,
            _is_entry_session(bar.ts_event),
        )
        if entry_signal == 1:
            self._reverse_to(OrderSide.BUY)
        elif entry_signal == -1:
            self._reverse_to(OrderSide.SELL)
        elif state == -1 and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif state == 1 and self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_state(self, bar: Bar) -> tuple[int, bool]:
        """Update both double EMAs and return ``(trend_state, ready)``."""
        price = bar.open.as_double()
        short_average = self._short_average.update(price)
        long_average = self._long_average.update(price)
        if short_average is None or long_average is None:
            return 0, False

        self._previous_state = _trend_state(price, short_average, long_average)
        return self._previous_state, True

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

    def _reverse_to(self, side: OrderSide) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        already_on_side = is_long if side == OrderSide.BUY else is_short
        if already_on_side:
            return

        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_average.reset()
        self._long_average.reset()
        self._previous_state = 0
