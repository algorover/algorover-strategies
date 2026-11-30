from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class MeanReversionIncrementalEntryConfig(StrategyConfig, frozen=True):
    """Configuration for the incremental mean-reversion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 30
    initial_percent: PositiveFloat = 5.0
    percent_step: PositiveFloat = 1.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class MeanReversionIncrementalEntry(Strategy):
    """Trade progressively larger deviations from a simple moving average.

    The source evaluates hourly bar lows for long entries and bar highs for
    short entries. Additional entries require a new extreme at least one
    configured percentage step beyond the preceding entry extreme. Positions
    close when the bar close returns to the moving average.
    """

    def __init__(self, config: MeanReversionIncrementalEntryConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._bars_seen = 0
        self._last_buy_price: float | None = None
        self._last_sell_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        long_entry, short_entry, close = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        has_pending = self._has_pending()

        ma = float(self._ma.value)
        if self._should_close(is_long=is_long, is_short=is_short, close=close, ma=ma):
            if not has_pending:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if has_pending:
            return

        if not is_long and not is_short:
            self._last_buy_price = None
            self._last_sell_price = None

        if is_long:
            if long_entry:
                self._submit_entry(OrderSide.BUY)
            return
        if is_short:
            if short_entry:
                self._submit_entry(OrderSide.SELL)
            return

        # The source checks the long branch first when both extremes trigger.
        if long_entry:
            self._submit_entry(OrderSide.BUY)
        elif short_entry:
            self._submit_entry(OrderSide.SELL)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        self._ma.update_raw(close)
        self._bars_seen += 1
        if self._bars_seen < int(self.config.ma_length):
            return None

        low = bar.low.as_double()
        high = bar.high.as_double()
        ma = float(self._ma.value)
        long_entry = self._entry_trigger(
            low,
            ma if self._last_buy_price is None else self._last_buy_price,
            float(self.config.initial_percent)
            if self._last_buy_price is None
            else float(self.config.percent_step),
            seek_lower=True,
        )
        short_entry = self._entry_trigger(
            high,
            ma if self._last_sell_price is None else self._last_sell_price,
            float(self.config.initial_percent)
            if self._last_sell_price is None
            else float(self.config.percent_step),
            seek_lower=False,
        )
        if not trade:
            return None
        if long_entry:
            self._last_buy_price = low
        if short_entry:
            self._last_sell_price = high
        return long_entry, short_entry, close

    @staticmethod
    def _entry_trigger(
        price: float,
        reference: float,
        threshold_percent: float,
        *,
        seek_lower: bool,
    ) -> bool:
        """Return whether a price crosses the directional percentage threshold."""

        directional_move = reference - price if seek_lower else price - reference
        return directional_move > 0.0 and directional_move / reference * 100.0 >= threshold_percent

    @staticmethod
    def _should_close(*, is_long: bool, is_short: bool, close: float, ma: float) -> bool:
        """Return whether the close has touched the average from the position side."""

        return (is_long and close >= ma) or (is_short and close <= ma)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide) -> None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ma.reset()
        self._bars_seen = 0
        self._last_buy_price = None
        self._last_sell_price = None
