from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    """Calculate Pine-compatible RSI using Wilder's moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, value: float) -> None:
        if self._previous is None:
            self._previous = value
            return
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) == self._period:
                self._average_gain = sum(self._gains) / self._period
                self._average_loss = sum(self._losses) / self._period
                self.initialized = True
        else:
            self._average_gain = (
                self._average_gain * (self._period - 1) + gain
            ) / self._period
            self._average_loss = (
                self._average_loss * (self._period - 1) + loss
            ) / self._period
        if not self.initialized:
            return
        assert self._average_gain is not None
        assert self._average_loss is not None
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous = None
        self.value = 50.0
        self.initialized = False


class _SignalState:
    """Advance indicators and return ``(entry_long, exit_long)`` signals."""

    def __init__(self, rsi_length: int, bb_length: int, bb_stddev: float) -> None:
        self._rsi = _WilderRsi(rsi_length)
        self._closes: deque[float] = deque(maxlen=bb_length)
        self._bb_length = bb_length
        self._bb_stddev = bb_stddev

    @property
    def rsi(self) -> float:
        return self._rsi.value

    def update(self, close: float) -> tuple[bool, bool] | None:
        self._rsi.update(close)
        self._closes.append(close)
        if not self._rsi.initialized or len(self._closes) < self._bb_length:
            return None
        values = list(self._closes)
        basis = sum(values) / self._bb_length
        variance = sum((value - basis) ** 2 for value in values) / self._bb_length
        lower = basis - self._bb_stddev * sqrt(variance)
        return close < lower and self._rsi.value < 30.0, self._rsi.value > 70.0

    def reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()


class MomentumOscillatorBollingerBandRsiConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_stddev: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 25.0
    cash_per_entry: PositiveFloat = 1000.0
    max_entries: PositiveInt = 50
    warmup_days: PositiveInt = 1


class MomentumOscillatorBollingerBandRsi(Strategy):
    """Long-only Bollinger lower-band reversal strategy filtered by RSI.

    FMZ 427123 enters when close is below the lower band and RSI is below 30.
    It exits when RSI exceeds 70 or the bar reaches the fixed take-profit or
    stop-loss level. Repeated signals may add up to the source pyramiding limit.
    """

    def __init__(self, config: MomentumOscillatorBollingerBandRsiConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            int(config.rsi_length),
            int(config.bb_length),
            float(config.bb_stddev),
        )
        self._entry_count = 0
        self._reference_price: float | None = None
        self._exit_pending = False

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
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals.update(bar.close.as_double())
        if signals is None or self._has_pending():
            return
        entry_long, exit_long = signals
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if not is_long:
            self._reset_position_state()
        if is_long and self._should_exit(bar, exit_long):
            self._exit_pending = True
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if (
            entry_long
            and not self._exit_pending
            and self._entry_count < int(self.config.max_entries)
        ):
            self._enter(bar.close.as_double())

    def _should_exit(self, bar: Bar, rsi_exit: bool) -> bool:
        if rsi_exit:
            return True
        if self._reference_price is None:
            return False
        take_level = self._reference_price * (1.0 + self.config.take_profit_pct / 100.0)
        stop_level = self._reference_price * (1.0 - self.config.stop_loss_pct / 100.0)
        return bar.low.as_double() <= stop_level or bar.high.as_double() >= take_level

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        assert self.instrument is not None
        raw_quantity = self.config.cash_per_entry / (
            price * float(self.instrument.multiplier)
        )
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        total_entries = self._entry_count + 1
        if self._reference_price is None:
            self._reference_price = price
        else:
            self._reference_price = (
                self._reference_price * self._entry_count + price
            ) / total_entries
        self._entry_count = total_entries

    def _reset_position_state(self) -> None:
        self._entry_count = 0
        self._reference_price = None
        self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._reset_position_state()
