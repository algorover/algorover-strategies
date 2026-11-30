from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _SimpleMovingAverage:
    """Maintain a Pine-compatible simple moving average over close prices."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period


def _cross_signals(
    previous_short: float | None,
    previous_medium: float | None,
    short: float | None,
    medium: float | None,
) -> tuple[bool, bool]:
    """Return the long and short signals using Pine crossover semantics."""
    if None in (previous_short, previous_medium, short, medium):
        return False, False
    assert previous_short is not None
    assert previous_medium is not None
    assert short is not None
    assert medium is not None
    long_signal = previous_short <= previous_medium and short > medium
    short_signal = previous_short >= previous_medium and short < medium
    return long_signal, short_signal


class TripleMovingAverageCrossoverConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 7
    medium_period: PositiveInt = 25
    long_period: PositiveInt = 99
    backtest_start_year: PositiveInt = 2020
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5


class TripleMovingAverageCrossover(Strategy):
    """Reverse between long and short positions on the 7/25 SMA crossover.

    The 99-period SMA is maintained because it is part of the source strategy,
    but its plotted fast signals are intentionally excluded from order logic in
    the FMZ source. A new opposite entry closes and reverses the net position.
    """

    def __init__(self, config: TripleMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = _SimpleMovingAverage(int(config.short_period))
        self._medium = _SimpleMovingAverage(int(config.medium_period))
        self._long = _SimpleMovingAverage(int(config.long_period))
        self._previous_short: float | None = None
        self._previous_medium: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar)
        if self._bar_year(bar) < int(self.config.backtest_start_year) or self._has_pending_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_market(OrderSide.BUY)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._submit_market(OrderSide.SELL)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        short = self._short.update(close)
        medium = self._medium.update(close)
        self._long.update(close)
        signals = _cross_signals(
            self._previous_short,
            self._previous_medium,
            short,
            medium,
        )
        if short is not None:
            self._previous_short = short
        if medium is not None:
            self._previous_medium = medium
        return signals

    @staticmethod
    def _bar_year(bar: Bar) -> int:
        return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).year

    def _submit_market(self, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short = _SimpleMovingAverage(int(self.config.short_period))
        self._medium = _SimpleMovingAverage(int(self.config.medium_period))
        self._long = _SimpleMovingAverage(int(self.config.long_period))
        self._previous_short = None
        self._previous_medium = None
