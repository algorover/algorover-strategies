from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DualMovingAverageAdaptiveStopEntryConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 14
    slow_period: PositiveInt = 28
    stop_loss_percent: PositiveFloat = 2.0
    take_profit_percent: PositiveFloat = 4.0
    trade_notional: PositiveFloat = 200.0
    warmup_days: PositiveInt = 2


class DualMovingAverageAdaptiveStopEntry(Strategy):
    """Trade SMA crossovers with the source Pine stop-limit entry semantics.

    FMZ strategy 473135 passes both ``stop`` and ``limit`` to ``strategy.entry``.
    Pine therefore creates stop-limit entries; despite their source variable names,
    these prices are not protective exits. Opposite entries reverse the net position.
    """

    def __init__(self, config: DualMovingAverageAdaptiveStopEntryConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_period))
        self._slow = SimpleMovingAverage(int(config.slow_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        long_signal, short_signal = self._advance(bar, trade=True)
        if long_signal:
            self._replace_entry(OrderSide.BUY, bar.close.as_double())
        elif short_signal:
            self._replace_entry(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        """Advance both SMAs and return ``(long_signal, short_signal)``."""
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)

        long_signal = short_signal = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and previous_fast is not None
            and previous_slow is not None
        ):
            current_fast = float(self._fast.value)
            current_slow = float(self._slow.value)
            long_signal, short_signal = self.cross_signals(
                previous_fast,
                previous_slow,
                current_fast,
                current_slow,
            )

        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = float(self._fast.value)
            self._previous_slow = float(self._slow.value)
        return long_signal, short_signal

    @staticmethod
    def cross_signals(
        previous_fast: float,
        previous_slow: float,
        current_fast: float,
        current_slow: float,
    ) -> tuple[bool, bool]:
        """Return Pine-compatible crossover and crossunder signals."""
        long_signal = previous_fast <= previous_slow and current_fast > current_slow
        short_signal = previous_fast >= previous_slow and current_fast < current_slow
        return long_signal, short_signal

    def _replace_entry(self, side: OrderSide, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        self.cancel_all_orders(self.config.instrument_id)
        quantity = self._reversal_quantity(side, close)
        if quantity is None:
            return

        stop_price, limit_price = self.entry_prices(
            close,
            float(self.config.stop_loss_percent),
            float(self.config.take_profit_percent),
        )
        order = self.order_factory.stop_limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=self.instrument.make_price(limit_price),
            trigger_price=self.instrument.make_price(stop_price),
        )
        self.submit_order(order)

    @staticmethod
    def entry_prices(
        close: float,
        stop_loss_percent: float,
        take_profit_percent: float,
    ) -> tuple[float, float]:
        """Return the source stop trigger and limit entry prices."""
        stop_price = close * (1.0 - stop_loss_percent / 100.0)
        limit_price = close * (1.0 + take_profit_percent / 100.0)
        return stop_price, limit_price

    def _reversal_quantity(self, side: OrderSide, close: float):
        """Return target quantity plus any opposing net position quantity."""
        assert self.instrument is not None
        target_raw = float(self.config.trade_notional) / (
            close * float(self.instrument.multiplier)
        )
        net_position = self.portfolio.net_position(self.config.instrument_id)
        if (side == OrderSide.BUY and net_position < 0) or (
            side == OrderSide.SELL and net_position > 0
        ):
            target_raw += float(abs(Decimal(net_position)))
        try:
            return self.instrument.make_qty(target_raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
