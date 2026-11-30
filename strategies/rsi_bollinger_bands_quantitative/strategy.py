from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RsiBollingerBandsQuantitativeStrategyConfig(StrategyConfig, frozen=True):
    """Configure the source's hourly long-only RSI and Bollinger strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    capital_percent: PositiveFloat = 100.0
    use_rsi: bool = True
    use_bollinger: bool = True
    bb_period: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    rsi_period: PositiveInt = 7
    rsi_limit: float = 30.0
    max_entries: PositiveInt = 5
    warmup_days: PositiveInt = 1


class RsiBollingerBandsQuantitativeStrategy(Strategy):
    """Enter oversold lower-band bars and close the long on a bullish bar."""

    def __init__(self, config: RsiBollingerBandsQuantitativeStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 < config.capital_percent <= 10000.0:
            raise ValueError("capital_percent must be in (0, 10000]")
        if not 1.0 <= config.bb_multiplier <= 100.0:
            raise ValueError("bb_multiplier must be between 1 and 100")
        if not 1.0 <= config.rsi_limit <= 49.0:
            raise ValueError("rsi_limit must be between 1 and 49")

        self.instrument: Instrument | None = None
        self._bb_values: deque[float] = deque(maxlen=config.bb_period)
        self._previous_rsi_close: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi: float | None = None
        self._entry_signal = False
        self._exit_signal = False
        self._base_quantity: float | None = None
        self._filled_entries = 0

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
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_signals(bar)
        if not self._indicators_ready():
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if not is_long:
            self._base_quantity = None
            self._filled_entries = 0

        # A zero-quantity opposite Pine entry closes an existing long without opening a short.
        if is_long and self._exit_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not self._entry_signal or self._filled_entries >= self.config.max_entries:
            return

        raw_quantity = self._base_quantity
        if raw_quantity is None:
            raw_quantity = self._calculate_entry_quantity(bar.close.as_double())
            if raw_quantity is None:
                return
            self._base_quantity = raw_quantity
        self._submit_entry(raw_quantity)

    def _update_signals(self, bar: Bar) -> None:
        """Update source-price indicators and retain signals for one completed bar."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (open_price + high + low + close) / 4.0
        self._bb_values.append(ohlc4)

        if self._previous_rsi_close is not None:
            change = close - self._previous_rsi_close
            self._update_rsi(max(change, 0.0), max(-change, 0.0))
        self._previous_rsi_close = close

        lower = self._lower_band(tuple(self._bb_values), self.config.bb_multiplier)
        self._entry_signal, self._exit_signal = self._source_signals(
            rsi=self._rsi,
            rsi_limit=self.config.rsi_limit,
            low=low,
            lower=lower,
            open_price=open_price,
            close=close,
            use_rsi=self.config.use_rsi,
            use_bollinger=self.config.use_bollinger,
        )

    def _update_rsi(self, gain: float, loss: float) -> None:
        """Apply Pine's RMA seed and recurrence to close-to-close changes."""
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._rsi_seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._rsi_seed_losses) / self.config.rsi_period
        else:
            weight = self.config.rsi_period - 1
            self._average_gain = (
                self._average_gain * weight + gain
            ) / self.config.rsi_period
            self._average_loss = (
                self._average_loss * weight + loss
            ) / self.config.rsi_period
        self._rsi = self._rsi_value(self._average_gain, self._average_loss)

    def _indicators_ready(self) -> bool:
        """Return whether every enabled source indicator has completed warm-up."""
        rsi_ready = not self.config.use_rsi or self._rsi is not None
        bollinger_ready = not self.config.use_bollinger or len(self._bb_values) == self.config.bb_period
        return rsi_ready and bollinger_ready

    def _calculate_entry_quantity(self, close: float) -> float | None:
        """Return the source's equity percentage converted to base quantity."""
        assert self.instrument is not None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            self.log.error(f"Balance unavailable: {self.instrument.quote_currency}")
            return None
        return balance.as_double() / close * self.config.capital_percent / 100.0

    def _submit_entry(self, raw_quantity: float) -> None:
        """Submit one source-sized long entry; later signals may pyramid to the limit."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning(f"Order quantity is invalid for the instrument: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if event.order_side == OrderSide.BUY:
            self._filled_entries += 1
        else:
            self._filled_entries = 0
            self._base_quantity = None

    @staticmethod
    def _lower_band(values: tuple[float, ...], multiplier: float) -> float | None:
        """Return Pine's population-standard-deviation lower band for a full window."""
        if not values:
            return None
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return mean - multiplier * variance**0.5

    @staticmethod
    def _rsi_value(average_gain: float, average_loss: float) -> float | None:
        """Return RSI in [0, 100], or None when both smoothed inputs are zero."""
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else None
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    @staticmethod
    def _source_signals(
        *,
        rsi: float | None,
        rsi_limit: float,
        low: float,
        lower: float | None,
        open_price: float,
        close: float,
        use_rsi: bool,
        use_bollinger: bool,
    ) -> tuple[bool, bool]:
        """Return the source's (long entry, long exit) signal pair."""
        rsi_passes = not use_rsi or (rsi is not None and rsi < rsi_limit)
        bollinger_passes = not use_bollinger or (lower is not None and low < lower)
        return rsi_passes and bollinger_passes, close > open_price

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bb_values.clear()
        self._previous_rsi_close = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._rsi = None
        self._entry_signal = False
        self._exit_signal = False
        self._base_quantity = None
        self._filled_entries = 0
