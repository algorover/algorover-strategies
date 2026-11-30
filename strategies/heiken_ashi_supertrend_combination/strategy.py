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
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class HeikinAshiBar:
    """Return structure for one synthetic Heikin-Ashi bar."""

    open: float
    high: float
    low: float
    close: float


class HeikinAshiState:
    """Build TradingView-style Heikin-Ashi bars from source OHLC bars."""

    def __init__(self) -> None:
        self.previous_open: float | None = None
        self.previous_close: float | None = None

    def update(self, open_: float, high: float, low: float, close: float) -> HeikinAshiBar:
        """Consume source OHLC and return the corresponding synthetic bar."""
        synthetic_close = (open_ + high + low + close) / 4.0
        if self.previous_open is None or self.previous_close is None:
            synthetic_open = (open_ + close) / 2.0
        else:
            synthetic_open = (self.previous_open + self.previous_close) / 2.0
        result = HeikinAshiBar(
            open=synthetic_open,
            high=max(high, synthetic_open, synthetic_close),
            low=min(low, synthetic_open, synthetic_close),
            close=synthetic_close,
        )
        self.previous_open = result.open
        self.previous_close = result.close
        return result

    def reset(self) -> None:
        """Clear the recursive synthetic candle state."""
        self.previous_open = None
        self.previous_close = None


class HeikinAshiSupertrendState:
    """Reproduce the source Pine v5 RMA and Supertrend direction state."""

    def __init__(self, atr_period: int, factor: float) -> None:
        if atr_period <= 0:
            raise ValueError("ATR period must be positive")
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.previous_lower_band: float | None = None
        self.previous_upper_band: float | None = None
        self.previous_supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int | None, str | None]:
        """Return `(line, direction, signal)` where signal is a direction flip."""
        previous_close = self.previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        previous_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) == self.atr_period:
                self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        self.previous_close = close
        if self.atr is None:
            return None, None, None

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        previous_lower = self.previous_lower_band
        previous_upper = self.previous_upper_band
        if previous_lower is not None and previous_close is not None:
            if not (lower_band > previous_lower or previous_close < previous_lower):
                lower_band = previous_lower
        if previous_upper is not None and previous_close is not None:
            if not (upper_band < previous_upper or previous_close > previous_upper):
                upper_band = previous_upper

        previous_direction = self.direction
        if previous_atr is None:
            direction = 1
        elif self.previous_supertrend == previous_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        supertrend = lower_band if direction == -1 else upper_band
        signal = None
        if previous_direction is not None and direction != previous_direction:
            signal = "LONG" if direction < previous_direction else "SHORT"
        self.previous_lower_band = lower_band
        self.previous_upper_band = upper_band
        self.previous_supertrend = supertrend
        self.direction = direction
        return supertrend, direction, signal

    def reset(self) -> None:
        """Clear indicator history while preserving configured parameters."""
        self.__init__(self.atr_period, self.factor)


def take_profit_price(entry_price: float, distance_reference: float, percent: float, side: str) -> float:
    """Return the source profit-in-ticks target as an absolute price."""
    distance = distance_reference * percent / 100.0
    if side == "LONG":
        return entry_price + distance
    if side == "SHORT":
        return entry_price - distance
    raise ValueError(f"Unsupported side: {side}")


class HeikenAshiSupertrendCombinationStrategyConfig(StrategyConfig, frozen=True):
    """FMZ 435475 configuration with the original indicator and target defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    factor: PositiveFloat = 3.0
    take_profit_percent: PositiveFloat = 1.1
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 15
    trade_start_ns: PositiveInt = 1


class HeikenAshiSupertrendCombinationStrategy(Strategy):
    """Trade both directions on Heikin-Ashi Supertrend flips with fixed-distance targets."""

    def __init__(self, config: HeikenAshiSupertrendCombinationStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.heikin_ashi = HeikinAshiState()
        self.supertrend = HeikinAshiSupertrendState(config.atr_period, config.factor)
        self.previous_source_close: float | None = None
        self.entry_order_id = None
        self.take_profit_order_id = None
        self.pending_side: str | None = None
        self.pending_distance_reference: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        source_close = bar.close.as_double()
        synthetic = self.heikin_ashi.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            source_close,
        )
        _, _, signal = self.supertrend.update(synthetic.high, synthetic.low, synthetic.close)
        distance_reference = self.previous_source_close
        self.previous_source_close = source_close
        if not allow_orders or signal is None or distance_reference is None:
            return
        if self.entry_order_id is not None:
            return
        self._enter(signal, distance_reference)

    def _enter(self, side: str, distance_reference: float) -> None:
        """Cancel the prior target and submit a Pine-style same-bar reversal entry."""
        assert self.instrument is not None
        if self.take_profit_order_id is not None:
            self.cancel_all_orders(self.config.instrument_id)
            self.take_profit_order_id = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        reversing = (side == "LONG" and is_short) or (side == "SHORT" and is_long)
        try:
            quantity = self.instrument.make_qty(
                self.config.quantity * (2.0 if reversing else 1.0),
                round_down=True,
            )
        except ValueError:
            self.log.warning(f"Configured order quantity is below the minimum: {self.config.quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.entry_order_id = order.client_order_id
        self.pending_side = side
        self.pending_distance_reference = distance_reference
        self.submit_order(order)

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id == self.take_profit_order_id:
            self.take_profit_order_id = None
            return
        if event.client_order_id != self.entry_order_id:
            return
        self.entry_order_id = None
        if self.instrument is None or self.pending_side is None or self.pending_distance_reference is None:
            return
        target = take_profit_price(
            event.last_px.as_double(),
            self.pending_distance_reference,
            self.config.take_profit_percent,
            self.pending_side,
        )
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if self.pending_side == "LONG" else OrderSide.BUY,
            quantity=self.instrument.make_qty(self.config.quantity, round_down=True),
            price=self.instrument.make_price(target),
            reduce_only=True,
        )
        self.take_profit_order_id = order.client_order_id
        self.pending_side = None
        self.pending_distance_reference = None
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.heikin_ashi.reset()
        self.supertrend.reset()
        self.previous_source_close = None
        self.entry_order_id = None
        self.take_profit_order_id = None
        self.pending_side = None
        self.pending_distance_reference = None
