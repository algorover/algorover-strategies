from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class NiftyRsiConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 2
    rsi_lower: float = 20.0
    rsi_upper: float = 70.0
    end_time_ns: int = 1_701_302_400_000_000_000
    warmup_days: PositiveInt = 4


class _RsiState:
    """Calculate Pine v4 RSI and report threshold crossings."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed_gains: deque[float] = deque(maxlen=period)
        self._seed_losses: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_rsi: float | None = None

    def update(self, close: float, lower: float, upper: float) -> tuple[bool, bool]:
        if self._previous_close is None:
            self._previous_close = close
            return False, False

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return False, False
            self._average_gain = sum(self._seed_gains) / self.period
            self._average_loss = sum(self._seed_losses) / self.period
        else:
            weight = self.period - 1
            self._average_gain = (self._average_gain * weight + gain) / self.period
            self._average_loss = (self._average_loss * weight + loss) / self.period

        current_rsi = self._rsi(self._average_gain, self._average_loss)
        if current_rsi is None:
            return False, False

        crossed_above = self._previous_rsi is not None and self._previous_rsi <= lower < current_rsi
        crossed_below = self._previous_rsi is not None and self._previous_rsi >= upper > current_rsi
        self._previous_rsi = current_rsi
        return crossed_above, crossed_below

    @staticmethod
    def _rsi(average_gain: float, average_loss: float) -> float | None:
        if average_gain == 0.0 and average_loss == 0.0:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._previous_close = None
        self._average_gain = None
        self._average_loss = None
        self._previous_rsi = None


class NiftyRsi(Strategy):
    """Long-only port of FMZ 439958 using daily RSI crossover signals.

    Each crossover above the lower threshold submits one additional unit, matching
    the source's pyramiding behavior. The plotted upper-threshold crossunder is
    calculated but does not exit a position because the FMZ source never uses it
    in an order command. Positions are closed from the configured end time onward.
    """

    def __init__(self, config: NiftyRsiConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.rsi_lower <= 100.0:
            raise ValueError("rsi_lower must be between 0 and 100")
        if not 0.0 <= config.rsi_upper <= 100.0:
            raise ValueError("rsi_upper must be between 0 and 100")
        if config.rsi_lower >= config.rsi_upper:
            raise ValueError("rsi_lower must be less than rsi_upper")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _RsiState(int(config.rsi_period))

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        buy_signal, _ = self._advance(bar)
        if buy_signal and not self._has_pending():
            self._enter_one_unit()

        if bar.ts_event >= self.config.end_time_ns:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        return self._rsi.update(
            bar.close.as_double(),
            self.config.rsi_lower,
            self.config.rsi_upper,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_one_unit(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(1)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
