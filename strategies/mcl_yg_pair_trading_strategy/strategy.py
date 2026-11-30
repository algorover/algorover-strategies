from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _SignalState:
    """Computed values for one completed bar."""

    close: float
    middle: float
    upper: float
    lower: float


class MclYgPairTradingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ daily Bollinger breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    std_length: PositiveInt = 20
    upper_offset: PositiveFloat = 1.0
    lower_offset: PositiveFloat = 1.0
    use_position_sizing: bool = True
    risk_percent: PositiveFloat = 0.5
    warmup_days: PositiveInt = 21


class MclYgPairTradingStrategy(Strategy):
    """Trade close-price Bollinger breakouts and exit at the moving average."""

    def __init__(self, config: MclYgPairTradingStrategyConfig) -> None:
        super().__init__(config)
        history_length = max(config.sma_length, config.std_length)
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=history_length)
        self._true_ranges: deque[float] = deque(maxlen=20)
        self._previous_close_for_atr: float | None = None
        self._atr: float | None = None
        self._previous_signal_state: _SignalState | None = None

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
            current = self._update_state(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
            if current is not None:
                self._previous_signal_state = current

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        current = self._update_state(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous = self._previous_signal_state
        self._previous_signal_state = current
        if current is None or previous is None or self._atr is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        enter_long, exit_long, enter_short, exit_short = self._signals(previous, current)
        if self.portfolio.is_net_long(self.config.instrument_id):
            if enter_short:
                self._reverse(OrderSide.SELL)
            elif exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_net_short(self.config.instrument_id):
            if enter_long:
                self._reverse(OrderSide.BUY)
            elif exit_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.portfolio.is_flat(self.config.instrument_id):
            if enter_long:
                self._enter(OrderSide.BUY)
            elif enter_short:
                self._enter(OrderSide.SELL)

    def _update_state(self, high: float, low: float, close: float) -> _SignalState | None:
        """Update ATR and close history, returning bands once both windows are full."""
        self._update_atr(high, low, close)
        self._closes.append(close)
        if len(self._closes) < max(self.config.sma_length, self.config.std_length):
            return None

        closes = list(self._closes)
        sma_values = closes[-self.config.sma_length :]
        std_values = closes[-self.config.std_length :]
        middle = sum(sma_values) / self.config.sma_length
        std_mean = sum(std_values) / self.config.std_length
        variance = sum((value - std_mean) ** 2 for value in std_values) / self.config.std_length
        deviation = math.sqrt(variance)
        return _SignalState(
            close=close,
            middle=middle,
            upper=middle + deviation * self.config.upper_offset,
            lower=middle - deviation * self.config.lower_offset,
        )

    def _update_atr(self, high: float, low: float, close: float) -> None:
        """Update the 20-period Wilder ATR used by the FMZ position sizing formula."""
        if self._previous_close_for_atr is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close_for_atr),
                abs(low - self._previous_close_for_atr),
            )
        self._previous_close_for_atr = close

        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == 20:
                self._atr = sum(self._true_ranges) / 20
            return
        self._atr = (self._atr * 19 + true_range) / 20

    @staticmethod
    def _signals(
        previous: _SignalState,
        current: _SignalState,
    ) -> tuple[bool, bool, bool, bool]:
        """Return entry-long, exit-long, entry-short, and exit-short signals."""
        enter_long = previous.close <= previous.upper and current.close > current.upper
        exit_long = previous.close >= previous.middle and current.close < current.middle
        enter_short = previous.close >= previous.lower and current.close < current.lower
        exit_short = previous.close <= previous.middle and current.close > current.middle
        return enter_long, exit_long, enter_short, exit_short

    def _reverse(self, order_side: OrderSide) -> None:
        """Close the current position and submit the opposite FMZ entry."""
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(order_side)

    def _enter(self, order_side: OrderSide) -> None:
        quantity = self._position_quantity()
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=order_side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self):
        """Return the FMZ ATR-risk quantity, or None when sizing is unavailable."""
        assert self.instrument is not None
        contracts = 1
        if self.config.use_position_sizing:
            if self._atr is None or self._atr <= 0:
                return None
            account = self.cache.account_for_venue(self.config.instrument_id.venue)
            if account is None:
                self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
                return None
            balance = account.balance_total(self.instrument.settlement_currency)
            if balance is None:
                self.log.error(f"Balance unavailable: {self.instrument.settlement_currency}")
                return None
            risk_equity = balance.as_double() * self.config.risk_percent / 100
            atr_currency = self._atr * float(self.instrument.multiplier)
            contracts = math.floor(risk_equity / atr_currency)
            if contracts <= 0:
                self.log.warning("Calculated quantity is below one contract")
                return None

        try:
            return self.instrument.make_qty(contracts, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated quantity is below the instrument minimum: {contracts}")
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close_for_atr = None
        self._atr = None
        self._previous_signal_state = None
