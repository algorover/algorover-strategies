from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SUPPORTED_RSI_SOURCES = frozenset(
    {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"},
)


def crossed_above(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossover state for completed values."""
    return previous is not None and current > level and previous <= level


def crossed_below(previous: float | None, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder state for completed values."""
    return previous is not None and current < level and previous >= level


def select_rsi_source(
    source: str,
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> float:
    """Return the selected Pine price source for one completed bar."""
    if source == "close":
        return close
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "open":
        return open_price
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + 2.0 * close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    raise ValueError(f"Unsupported RSI source: {source}")


def source_signals(
    *,
    close: float,
    previous_open: float | None,
    previous_close: float | None,
    current_rsi: float,
    previous_rsi: float | None,
    overbought_level: float,
    oversold_level: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit decisions."""
    if previous_open is None or previous_close is None:
        return False, False, False, False

    bullish_pattern = close > previous_open and previous_close < previous_open
    bearish_pattern = close < previous_open and previous_close > previous_open
    oversold_now_or_prior = current_rsi <= oversold_level or (
        previous_rsi is not None and previous_rsi <= oversold_level
    )
    overbought_now_or_prior = current_rsi >= overbought_level or (
        previous_rsi is not None and previous_rsi >= overbought_level
    )
    return (
        oversold_now_or_prior and bullish_pattern,
        overbought_now_or_prior and bearish_pattern,
        crossed_above(previous_rsi, current_rsi, 60.0),
        crossed_below(previous_rsi, current_rsi, 40.0),
    )


class RsiEngulfingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ source inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_source: str = "close"
    rsi_period: PositiveInt = 9
    overbought_level: PositiveFloat = 60.0
    oversold_level: PositiveFloat = 25.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class RsiEngulfingStrategy(Strategy):
    """Hourly bar-close implementation of FMZ strategy 437488."""

    def __init__(self, config: RsiEngulfingStrategyConfig) -> None:
        super().__init__(config)
        if config.rsi_source not in SUPPORTED_RSI_SOURCES:
            raise ValueError(f"Unsupported RSI source: {config.rsi_source}")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, MovingAverageType.WILDER)
        self.previous_open: float | None = None
        self.previous_close: float | None = None
        self.previous_rsi: float | None = None
        self.position_quantity = 0.0
        self._pending_order_ids: set = set()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        long_entry, short_entry, long_exit, short_exit = self._update_signal_state(bar)
        if not self.rsi.initialized or self._pending_order_ids:
            return

        if self.position_quantity > 0.0 and long_exit:
            self._submit_position_target(0.0, "LONG_EXIT")
        elif self.position_quantity < 0.0 and short_exit:
            self._submit_position_target(0.0, "SHORT_EXIT")
        elif long_entry:
            self._submit_position_target(self.config.trade_size, "LONG_ENTRY")
        elif short_entry:
            self._submit_position_target(-self.config.trade_size, "SHORT_ENTRY")

    def _update_signal_state(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        """Evaluate the source against prior state, then commit the current bar."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source_value = select_rsi_source(
            self.config.rsi_source,
            open_price=open_price,
            high=high,
            low=low,
            close=close,
        )
        self.rsi.update_raw(source_value)

        decisions = (False, False, False, False)
        if self.rsi.initialized:
            current_rsi = self.rsi.value * 100.0
            decisions = source_signals(
                close=close,
                previous_open=self.previous_open,
                previous_close=self.previous_close,
                current_rsi=current_rsi,
                previous_rsi=self.previous_rsi,
                overbought_level=self.config.overbought_level,
                oversold_level=self.config.oversold_level,
            )
            self.previous_rsi = current_rsi

        self.previous_open = open_price
        self.previous_close = close
        return decisions

    def _submit_position_target(self, target_quantity: float, tag: str) -> None:
        """Submit the market delta needed for entry, reversal, or conditional exit."""
        assert self.instrument is not None
        delta = target_quantity - self.position_quantity
        if delta == 0.0:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if delta > 0.0 else OrderSide.SELL,
            quantity=self.instrument.make_qty(abs(delta)),
            tags=[tag],
        )
        self._pending_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        """Maintain the net position quantity after each market fill."""
        self._pending_order_ids.discard(event.client_order_id)
        fill_quantity = event.last_qty.as_double()
        if event.order_side == OrderSide.BUY:
            self.position_quantity += fill_quantity
        else:
            self.position_quantity -= fill_quantity

    def on_order_rejected(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_order_canceled(self, event) -> None:
        self._pending_order_ids.discard(event.client_order_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.previous_open = None
        self.previous_close = None
        self.previous_rsi = None
        self.position_quantity = 0.0
        self._pending_order_ids.clear()
