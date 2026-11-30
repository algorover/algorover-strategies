from __future__ import annotations

from collections import deque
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


class _PineSma:
    """Return Pine-style SMA values after a complete source window exists."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()


def crossed_over(
    previous_left: float | None,
    left: float,
    previous_right: float | None,
    right: float | None,
) -> bool:
    """Return Pine-style crossover status for two populated series."""
    return (
        previous_left is not None
        and previous_right is not None
        and right is not None
        and previous_left <= previous_right
        and left > right
    )


def crossed_under(
    previous_left: float | None,
    left: float,
    previous_right: float | None,
    right: float | None,
) -> bool:
    """Return Pine-style crossunder status for two populated series."""
    return (
        previous_left is not None
        and previous_right is not None
        and right is not None
        and previous_left >= previous_right
        and left < right
    )


class _SignalState:
    """Maintain the delayed Gann state and return the current signal pair."""

    def __init__(self, high_period: int, low_period: int) -> None:
        self.high_sma = _PineSma(high_period)
        self.low_sma = _PineSma(low_period)
        self.direction: int | None = None
        self.previous_high_sma: float | None = None
        self.previous_low_sma: float | None = None
        self.previous_close: float | None = None
        self.previous_hilo: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Return ``(buy, sell)`` after updating one completed source bar."""
        current_high_sma = self.high_sma.update(high)
        current_low_sma = self.low_sma.update(low)

        # Pine applies nz before the one-bar delay, so missing prior SMAs are zero.
        previous_high = self.previous_high_sma or 0.0
        previous_low = self.previous_low_sma or 0.0
        direction = 1 if close > previous_high else (-1 if close < previous_low else 0)
        if direction != 0:
            self.direction = direction

        current_hilo = current_high_sma if self.direction == -1 else current_low_sma
        buy = crossed_over(
            self.previous_close,
            close,
            self.previous_hilo,
            current_hilo,
        )
        sell = crossed_under(
            self.previous_close,
            close,
            self.previous_hilo,
            current_hilo,
        )

        self.previous_high_sma = current_high_sma
        self.previous_low_sma = current_low_sma
        self.previous_close = close
        self.previous_hilo = current_hilo
        return buy, sell

    def reset(self) -> None:
        self.high_sma.reset()
        self.low_sma.reset()
        self.direction = None
        self.previous_high_sma = None
        self.previous_low_sma = None
        self.previous_close = None
        self.previous_hilo = None


class GannHighLowConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ Gann High Low strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    high_period: PositiveInt = 13
    low_period: PositiveInt = 21
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4


class GannHighLow(Strategy):
    """Reverse positions when the close crosses the state-selected SMA.

    The source has no independent stop-loss or take-profit behavior. An
    opposite signal replaces the current position with a market entry.
    """

    def __init__(self, config: GannHighLowConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal_state = _SignalState(config.high_period, config.low_period)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell = self._update(bar)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
        elif sell and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update source series and return the current ``(buy, sell)`` pair."""
        return self.signal_state.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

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
            quantity = self.instrument.make_qty(float(self.config.trade_size), round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal_state.reset()
