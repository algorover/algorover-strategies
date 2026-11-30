from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


class DynamicThirdBarAdaptiveTrailingStopConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    trail_bars: PositiveInt = 1
    position_size_pct: PositiveFloat = 250.0
    warmup_days: PositiveInt = 21


@dataclass(frozen=True)
class _BarValues:
    """Minimal OHLC values needed by signals and trailing stops."""

    open: float
    high: float
    low: float
    close: float


class DynamicThirdBarAdaptiveTrailingStop(Strategy):
    """Two-bar thirds signals with previous-bar adaptive stops."""

    def __init__(self, config: DynamicThirdBarAdaptiveTrailingStopConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._bars: deque[_BarValues] = deque(maxlen=config.trail_bars)
        self._active_stop: float | None = None
        self._pending_reversal_side: OrderSide | None = None
        self._pending_reversal_price: float | None = None
        self._was_position_open = False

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
            self._bars.append(self._values(data))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        current = self._values(bar)
        previous = self._bars[-1] if self._bars else None
        signal = self._signal_side(previous, current)
        trailing_reference = self._bars[0] if len(self._bars) == self.config.trail_bars else None

        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            self._bars.append(current)
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            self._bars.append(current)
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_open = is_long or is_short
        self._sync_position_state(is_open)

        # The stop set after one completed bar becomes active on the next bar.
        if is_open and self._stop_crossed(is_long=is_long, high=current.high, low=current.low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars.append(current)
            return

        if is_open and signal is not None:
            reversing = (is_long and signal == OrderSide.SELL) or (is_short and signal == OrderSide.BUY)
            if reversing:
                self._pending_reversal_side = signal
                self._pending_reversal_price = current.close
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._bars.append(current)
                return

        if is_open and trailing_reference is not None:
            self._active_stop = trailing_reference.low if is_long else trailing_reference.high
        elif not is_open and signal is not None:
            self._enter(signal, current.close)

        self._bars.append(current)

    def on_position_closed(self, event) -> None:
        """Submit an opposite entry only after the prior position closes."""
        if self._pending_reversal_side is None or self._pending_reversal_price is None:
            return
        side = self._pending_reversal_side
        price = self._pending_reversal_price
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self._was_position_open = False
        self._active_stop = None
        self._enter(side, price)

    @staticmethod
    def _values(bar: Bar) -> _BarValues:
        """Return plain OHLC values from a NautilusTrader bar."""
        return _BarValues(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    @staticmethod
    def _thirds(bar: _BarValues) -> tuple[float, float]:
        """Return the inclusive lower and upper third boundaries."""
        bar_range = bar.high - bar.low
        return bar.low + bar_range / 3.0, bar.high - bar_range / 3.0

    @classmethod
    def _signal_side(cls, previous: _BarValues | None, current: _BarValues) -> OrderSide | None:
        """Return BUY, SELL, or None from the exact two-bar FMZ rules."""
        if previous is None:
            return None

        previous_lower, previous_upper = cls._thirds(previous)
        current_lower, current_upper = cls._thirds(current)
        previous_bullish = previous.close >= previous_upper and (
            previous.open <= previous_lower
            or previous.open >= previous_upper
            or previous_lower < previous.open < previous_upper
        )
        current_bullish = current.close >= current_upper and (
            current.open <= current_lower or current.open >= current_upper
        )
        if previous_bullish and current_bullish:
            return OrderSide.BUY

        previous_bearish = previous.close <= previous_lower and (
            previous.open >= previous_upper
            or previous.open <= previous_lower
            or previous_lower < previous.open < previous_upper
        )
        current_bearish = current.close <= current_lower and (
            current.open <= current_lower or current.open >= current_upper
        )
        return OrderSide.SELL if previous_bearish and current_bearish else None

    def _sync_position_state(self, is_open: bool) -> None:
        if is_open and not self._was_position_open:
            self._active_stop = None
        elif not is_open:
            self._active_stop = None
        self._was_position_open = is_open

    def _stop_crossed(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._active_stop is None:
            return False
        return low <= self._active_stop if is_long else high >= self._active_stop

    @staticmethod
    def _quantity_from_equity(*, equity: float, close: float, position_size_pct: float) -> float:
        """Return base quantity for a percentage-of-equity market entry."""
        return equity * position_size_pct / 100.0 / close

    def _enter(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        account = self.portfolio.account(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            self.log.error(f"Quote balance unavailable: {self.instrument.quote_currency}")
            return
        raw_quantity = self._quantity_from_equity(
            equity=balance.as_double(),
            close=close,
            position_size_pct=self.config.position_size_pct,
        )
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning(f"Calculated order quantity is invalid: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._active_stop = None
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self._was_position_open = False
