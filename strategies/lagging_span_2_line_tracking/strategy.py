"""FMZ Lagging Span 2 line tracking strategy using completed hourly bars."""

from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover_signal(
    *,
    previous_close: float,
    close: float,
    previous_line: float,
    line: float,
    long_only: bool,
) -> str | None:
    """Return the Pine crossover direction for two consecutive completed bars."""
    if close > line and previous_close <= previous_line:
        return "LONG"
    if not long_only and line > close and previous_line <= previous_close:
        return "SHORT"
    return None


def protective_prices(
    *,
    entry_price: float,
    tick_size: float,
    side: OrderSide,
    take_profit_ticks: int,
    stop_loss_ticks: int,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices from Pine tick distances."""
    if side == OrderSide.BUY:
        return (
            entry_price + take_profit_ticks * tick_size,
            entry_price - stop_loss_ticks * tick_size,
        )
    return (
        entry_price - take_profit_ticks * tick_size,
        entry_price + stop_loss_ticks * tick_size,
    )


class _DelayedDonchianMidpoint:
    """Return the midpoint displaced backward by the configured source offset."""

    def __init__(self, period: int, displacement: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._midpoints: deque[float] = deque(maxlen=displacement)

    def update(self, high: float, low: float) -> float | None:
        """Add one bar and return leadLine[displacement - 1] when ready."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        self._midpoints.append((max(self._highs) + min(self._lows)) / 2.0)
        if len(self._midpoints) < self._midpoints.maxlen:
            return None
        return self._midpoints[0]


class LaggingSpan2LineTrackingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable FMZ inputs and fixed size."""

    instrument_id: InstrumentId
    bar_type: BarType
    lagging_span_period: PositiveInt = 52
    displacement: PositiveInt = 26
    long_only: bool = False
    long_take_profit_ticks: PositiveInt = 10000
    long_stop_loss_ticks: PositiveInt = 7500
    short_take_profit_ticks: PositiveInt = 20000
    short_stop_loss_ticks: PositiveInt = 7500
    trade_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class LaggingSpan2LineTrackingStrategy(Strategy):
    """Trade close crossovers of the delayed Donchian midpoint.

    Pine profit and loss values are tick distances from the actual entry fill.
    Protective orders are therefore created after the position-open event.
    An opposite signal first closes the current position, then opens the source
    direction so the net-position lifecycle matches Pine strategy reversal.
    """

    def __init__(self, config: LaggingSpan2LineTrackingStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._reset_state()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        signal = self._update_signal(bar)
        if signal is None or self._entry_pending or self._reverse_side is not None:
            return
        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id, strategy_id=self.id
        ):
            return
        if signal == "LONG" and not self.portfolio.is_net_long(self.config.instrument_id):
            self._act_on_signal(OrderSide.BUY)
        elif signal == "SHORT" and not self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            self._act_on_signal(OrderSide.SELL)

    def _update_signal(self, bar: Bar) -> str | None:
        """Update the delayed line and return a crossover after two ready bars."""
        close = bar.close.as_double()
        line = self._line.update(bar.high.as_double(), bar.low.as_double())
        if line is None:
            return None
        signal = None
        if self._previous_close is not None and self._previous_line is not None:
            signal = crossover_signal(
                previous_close=self._previous_close,
                close=close,
                previous_line=self._previous_line,
                line=line,
                long_only=self.config.long_only,
            )
        self._previous_close = close
        self._previous_line = line
        return signal

    def _act_on_signal(self, side: OrderSide) -> None:
        """Enter from flat or serialize a close followed by the opposite entry."""
        if self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id
        ):
            self._reverse_side = side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side)

    def _enter(self, side: OrderSide) -> None:
        """Submit the source-equivalent fixed-size market entry."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(
                float(self.config.trade_quantity), round_down=True
            )
        except ValueError:
            return
        order = self.order_factory.market(
            self.instrument.id,
            side,
            quantity,
            tags=["ENTRY"],
        )
        self._entry_pending = True
        self._entry_order_id = order.client_order_id
        self.submit_order(order)

    def on_position_opened(self, event: PositionOpened) -> None:
        """Attach take-profit and stop-loss orders at source tick distances."""
        if self.instrument is None or event.instrument_id != self.config.instrument_id:
            return
        self._entry_pending = False
        self._entry_order_id = None
        tick_size = self.instrument.price_increment.as_double()
        if event.entry == OrderSide.BUY:
            exit_side = OrderSide.SELL
            take_profit_ticks = self.config.long_take_profit_ticks
            stop_loss_ticks = self.config.long_stop_loss_ticks
        else:
            exit_side = OrderSide.BUY
            take_profit_ticks = self.config.short_take_profit_ticks
            stop_loss_ticks = self.config.short_stop_loss_ticks
        take_profit, stop_loss = protective_prices(
            entry_price=event.avg_px_open,
            tick_size=tick_size,
            side=event.entry,
            take_profit_ticks=take_profit_ticks,
            stop_loss_ticks=stop_loss_ticks,
        )
        take_profit_order = self.order_factory.limit(
            self.instrument.id,
            exit_side,
            event.quantity,
            self.instrument.make_price(take_profit),
            post_only=False,
            reduce_only=True,
            tags=["TAKE_PROFIT"],
        )
        stop_loss_order = self.order_factory.stop_market(
            self.instrument.id,
            exit_side,
            event.quantity,
            self.instrument.make_price(stop_loss),
            reduce_only=True,
            tags=["STOP_LOSS"],
        )
        self.submit_order(take_profit_order, position_id=event.position_id)
        self.submit_order(stop_loss_order, position_id=event.position_id)

    def on_position_closed(self, event: PositionClosed) -> None:
        """Cancel the sibling exit and continue a queued Pine-style reversal."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        reverse_side = self._reverse_side
        self._reverse_side = None
        if reverse_side is not None:
            self._enter(reverse_side)

    def on_order_rejected(self, event) -> None:
        """Release an entry gate when the corresponding market order is rejected."""
        if event.client_order_id == self._entry_order_id:
            self._entry_pending = False
            self._entry_order_id = None

    def on_order_denied(self, event) -> None:
        """Release an entry gate when risk denies the corresponding market order."""
        if event.client_order_id == self._entry_order_id:
            self._entry_pending = False
            self._entry_order_id = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        """Recreate rolling data and transient order lifecycle state."""
        self._line = _DelayedDonchianMidpoint(
            self.config.lagging_span_period,
            self.config.displacement,
        )
        self._previous_close: float | None = None
        self._previous_line: float | None = None
        self._entry_pending = False
        self._entry_order_id = None
        self._reverse_side: OrderSide | None = None
