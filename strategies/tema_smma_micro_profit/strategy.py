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


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def fmz_action(
    *,
    previous_tema: float,
    previous_sma: float,
    tema: float,
    sma: float,
    smma: float,
    close: float,
    average_entry_price: float | None,
    entry_count: int,
    min_gain_percent: float,
    average_price_protection: bool,
    gain_protection: bool,
    max_entries: int = 100,
) -> str | None:
    """Return the order action produced by the executable PineScript rules."""
    long_condition = crossover(previous_tema, previous_sma, tema, sma) and tema < smma
    entry_allowed = (
        not average_price_protection
        or average_entry_price is None
        or close <= average_entry_price
    )
    if long_condition and entry_allowed and entry_count < max_entries:
        return "ENTER_LONG"

    short_condition = crossunder(previous_tema, previous_sma, tema, sma)
    gain_multiplier = 1.0 + min_gain_percent * 0.01
    exit_allowed = (
        not gain_protection
        or (
            average_entry_price is not None
            and close >= gain_multiplier * average_entry_price
        )
    )
    if short_condition and average_entry_price is not None and exit_allowed:
        return "EXIT_LONG"
    return None


class _PineEma:
    """Calculate an EMA using Pine's first-value seed."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if not self.initialized:
            self.value = value
            self.initialized = True
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False


class _Tema:
    """Calculate the triple exponential moving average from three EMA stages."""

    def __init__(self, period: int) -> None:
        self.first = _PineEma(period)
        self.second = _PineEma(period)
        self.third = _PineEma(period)
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return self.third.initialized

    def update_raw(self, value: float) -> None:
        self.first.update_raw(value)
        self.second.update_raw(self.first.value)
        self.third.update_raw(self.second.value)
        self.value = 3.0 * self.first.value - 3.0 * self.second.value + self.third.value

    def reset(self) -> None:
        self.first.reset()
        self.second.reset()
        self.third.reset()
        self.value = 0.0


class _RollingSma:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _Smma:
    """Calculate Pine's SMA-seeded smoothed moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed = _RollingSma(period)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if not self.initialized:
            self.seed.update_raw(value)
            if self.seed.initialized:
                self.value = self.seed.value
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + value) / self.period

    def reset(self) -> None:
        self.seed.reset()
        self.value = 0.0
        self.initialized = False


class TemaSmmaMicroProfitConfig(StrategyConfig, frozen=True):
    """Configuration for the FMZ TEMA and SMMA micro-profit strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    tema_length: PositiveInt = 5
    sma_length: PositiveInt = 3
    smma_length: PositiveInt = 30
    min_gain_percent: PositiveFloat = 2.0
    average_price_protection: bool = True
    gain_protection: bool = True
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class TemaSmmaMicroProfit(Strategy):
    """Bar-based migration of FMZ strategy 427372."""

    def __init__(self, config: TemaSmmaMicroProfitConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.tema = _Tema(config.tema_length)
        self.tema_sma = _RollingSma(config.sma_length)
        self.smma = _Smma(config.smma_length)
        self.previous_tema: float | None = None
        self.previous_sma: float | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.tema.update_raw(close)
        self.tema_sma.update_raw(self.tema.value)
        self.smma.update_raw(close)
        if not self.tema_sma.initialized:
            return

        tema = self.tema.value
        sma = self.tema_sma.value
        previous_tema = self.previous_tema
        previous_sma = self.previous_sma
        self.previous_tema = tema
        self.previous_sma = sma
        if (
            not self.smma.initialized
            or not trade
            or previous_tema is None
            or previous_sma is None
            or self._has_pending_orders()
        ):
            return

        average_entry_price, entry_count = self._position_state()
        action = fmz_action(
            previous_tema=previous_tema,
            previous_sma=previous_sma,
            tema=tema,
            sma=sma,
            smma=self.smma.value,
            close=close,
            average_entry_price=average_entry_price,
            entry_count=entry_count,
            min_gain_percent=self.config.min_gain_percent,
            average_price_protection=self.config.average_price_protection,
            gain_protection=self.config.gain_protection,
        )
        if action == "ENTER_LONG":
            self._enter_long()
        elif action == "EXIT_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _position_state(self) -> tuple[float | None, int]:
        """Return average open price and approximate unit entry count."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        long_positions = [position for position in positions if position.is_long]
        if not long_positions:
            return None, 0
        position = long_positions[0]
        average_entry_price = float(position.avg_px_open)
        units = position.quantity.as_double() / self.config.order_quantity
        return average_entry_price, max(1, int(round(units)))

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.order_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is invalid: {self.config.order_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.tema.reset()
        self.tema_sma.reset()
        self.smma.reset()
        self.previous_tema = None
        self.previous_sma = None
