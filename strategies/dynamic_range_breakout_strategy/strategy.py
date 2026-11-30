from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DynamicRangeBreakoutStrategyConfig(StrategyConfig, frozen=True):
    """Configure the daily lower-band breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    capital_percent: PositiveFloat = 100.0
    length: PositiveInt = 25
    bollinger_multiplier: PositiveFloat = 2.0
    use_body_filter: bool = False
    use_color_filter: bool = False
    body_period: PositiveInt = 10
    max_entries: PositiveInt = 10
    from_year: PositiveInt = 1900
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    warmup_days: PositiveInt = 30


class DynamicRangeBreakoutStrategy(Strategy):
    """Buy lower-band breaks and close on large bullish candle bodies."""

    def __init__(self, config: DynamicRangeBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._lows: deque[float] = deque(maxlen=config.length)
        self._bodies: deque[float] = deque(maxlen=config.body_period)
        self._entry_quantity: float | None = None
        self._entry_count = 0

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
            self._update_windows(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_windows(bar)
        if signal is None:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._reset_entry_state()

        event_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        entry_signal, exit_signal = signal
        if event_date > self._end_date() or exit_signal:
            if is_long or is_short:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id)
            self._reset_entry_state()
            return

        if not entry_signal or not self._inside_entry_window(event_date):
            return
        if self._entry_count >= self.config.max_entries:
            return
        if is_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id)

        self._submit_long(bar.close.as_double())

    def _update_windows(self, bar: Bar) -> tuple[bool, bool] | None:
        """Update source-price windows and return current entry and exit signals."""
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(close - open_price)
        self._lows.append(low)
        self._bodies.append(body)
        if len(self._lows) < self.config.length or len(self._bodies) < self.config.body_period:
            return None

        lower = self._lower_band(tuple(self._lows), self.config.bollinger_multiplier)
        average_body = sum(self._bodies) / len(self._bodies)
        return self._signal_flags(
            low=low,
            lower=lower,
            open_price=open_price,
            close=close,
            body=body,
            average_body=average_body,
            use_body_filter=self.config.use_body_filter,
            use_color_filter=self.config.use_color_filter,
        )

    def _submit_long(self, close: float) -> None:
        """Submit one source-sized long entry and retain its size while invested."""
        assert self.instrument is not None
        if self._entry_quantity is None:
            account = self.portfolio.account(self.config.instrument_id.venue)
            if account is None:
                self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
                return
            balance = account.balance_total(self.instrument.quote_currency)
            self._entry_quantity = self._source_quantity(
                equity=balance.as_double(),
                close=close,
                capital_percent=self.config.capital_percent,
            )

        try:
            quantity = self.instrument.make_qty(self._entry_quantity)
        except ValueError:
            self.log.warning("Calculated quantity is invalid for the instrument")
            return

        # Reusing the initial quantity matches the source series while a position is open.
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_count += 1

    def _reset_entry_state(self) -> None:
        self._entry_quantity = None
        self._entry_count = 0

    def _inside_entry_window(self, event_date) -> bool:
        return self._start_date() < event_date <= self._end_date()

    def _start_date(self):
        return datetime(
            self.config.from_year,
            self.config.from_month,
            self.config.from_day,
            tzinfo=timezone.utc,
        ).date()

    def _end_date(self):
        return datetime(
            self.config.to_year,
            self.config.to_month,
            self.config.to_day,
            tzinfo=timezone.utc,
        ).date()

    @staticmethod
    def _lower_band(values: tuple[float, ...], multiplier: float) -> float:
        """Return the population-standard-deviation lower band used by Pine."""
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return mean - multiplier * sqrt(variance)

    @staticmethod
    def _source_quantity(equity: float, close: float, capital_percent: float) -> float:
        """Return base quantity from source equity percentage and signal close."""
        return equity / close * capital_percent / 100.0

    @staticmethod
    def _signal_flags(
        *,
        low: float,
        lower: float,
        open_price: float,
        close: float,
        body: float,
        average_body: float,
        use_body_filter: bool,
        use_color_filter: bool,
    ) -> tuple[bool, bool]:
        """Return the source entry and exit flags for one completed bar."""
        body_allowed = body > average_body / 2.0 or not use_body_filter
        color_allowed = close < open_price or not use_color_filter
        entry_signal = low < lower and color_allowed and body_allowed
        exit_signal = close > open_price and body > average_body / 2.0
        return entry_signal, exit_signal

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._lows.clear()
        self._bodies.clear()
        self._reset_entry_state()
