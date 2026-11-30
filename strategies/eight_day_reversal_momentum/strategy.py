from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class EightDayReversalMomentumConfig(StrategyConfig, frozen=True):
    """Configuration for the hourly reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 5
    run_length: PositiveInt = 8
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class _SignalState:
    """Replicate Pine ``barssince`` state and return ``(buy, sell)`` signals."""

    def __init__(self, run_length: int) -> None:
        self.run_length = run_length
        self.bars_since_below: int | None = None
        self.bars_since_above: int | None = None
        self.previous_buy_trigger = False
        self.previous_sell_trigger = False

    def update(self, close: float, sma: float) -> tuple[bool, bool]:
        buy = self.previous_buy_trigger and close <= sma
        sell = self.previous_sell_trigger and close >= sma

        self.bars_since_below = self._advance(self.bars_since_below, close < sma)
        self.bars_since_above = self._advance(self.bars_since_above, close > sma)
        self.previous_buy_trigger = (
            self.bars_since_below is not None and self.bars_since_below >= self.run_length
        )
        self.previous_sell_trigger = (
            self.bars_since_above is not None and self.bars_since_above >= self.run_length
        )
        return buy, sell

    @staticmethod
    def _advance(previous: int | None, condition: bool) -> int | None:
        if condition:
            return 0
        return None if previous is None else previous + 1


class EightDayReversalMomentum(Strategy):
    """Hourly two-sided mean-reversion port of FMZ strategy 434294.

    A long entry follows a completed run without a close below the SMA and a
    subsequent close at or below it. A short entry mirrors that rule. Positions
    close after price returns through the SMA in the profitable direction.
    """

    def __init__(self, config: EightDayReversalMomentumConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._signals = _SignalState(int(config.run_length))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        warmup_start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=warmup_start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar)
        if signal is None or self._has_pending():
            return
        buy, sell, close, sma = signal
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # Pine submits the short entry after the long entry, so short wins if
        # equality produces both signals on the same bar.
        if sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL)
            return
        if buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY)
            return

        if (is_long and close > sma) or (is_short and close < sma):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_signal(self, bar: Bar) -> tuple[bool, bool, float, float] | None:
        close = bar.close.as_double()
        self._sma.update_raw(close)
        if not self._sma.initialized:
            return None
        sma = float(self._sma.value)
        buy, sell = self._signals.update(close, sma)
        return buy, sell, close, sma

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
        self._sma.reset()
        self._signals = _SignalState(int(self.config.run_length))
