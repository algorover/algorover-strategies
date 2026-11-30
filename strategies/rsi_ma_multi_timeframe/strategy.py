from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def simple_moving_average(values: list[float], length: int) -> float | None:
    """Return the arithmetic mean of the latest complete window."""
    if length < 1:
        raise ValueError("SMA length must be positive")
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a WMA with the greatest weight on the newest value."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


class PineRsi:
    """Calculate RSI with Pine's Wilder moving-average initialization."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RSI length must be positive")
        self.length = length
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Return the RSI value after accepting one completed close."""
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.length:
                return None
            self.average_gain = sum(self.seed_gains) / self.length
            self.average_loss = sum(self.seed_losses) / self.length
        else:
            self.average_gain = (self.average_gain * (self.length - 1) + gain) / self.length
            self.average_loss = (self.average_loss * (self.length - 1) + loss) / self.length
        if self.average_loss == 0.0:
            return 100.0
        if self.average_gain == 0.0:
            return 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class RsiMaMultiTimeframeSignal:
    """Combine the two simultaneous crossover conditions enabled by default."""

    def __init__(self, *, rsi_length: int, trend_ma_length: int, with_ma_length: int) -> None:
        if trend_ma_length < 1 or with_ma_length < 1:
            raise ValueError("Moving-average lengths must be positive")
        self.rsi = PineRsi(rsi_length)
        self.closes: deque[float] = deque(maxlen=with_ma_length)
        self.rsi_values: deque[float] = deque(maxlen=trend_ma_length)
        self.with_ma_length = with_ma_length
        self.trend_ma_length = trend_ma_length
        self.previous_close: float | None = None
        self.previous_price_ma: float | None = None
        self.previous_rsi: float | None = None
        self.previous_trend_ma: float | None = None

    def update(self, close: float) -> str | None:
        """Return ENTER, EXIT, or None after processing one completed bar."""
        self.closes.append(close)
        current_rsi = self.rsi.update(close)
        current_price_ma = simple_moving_average(list(self.closes), self.with_ma_length)
        current_trend_ma: float | None = None
        if current_rsi is not None:
            self.rsi_values.append(current_rsi)
            current_trend_ma = weighted_moving_average(list(self.rsi_values), self.trend_ma_length)

        result: str | None = None
        ready = (
            current_rsi is not None
            and current_price_ma is not None
            and current_trend_ma is not None
            and self.previous_close is not None
            and self.previous_price_ma is not None
            and self.previous_rsi is not None
            and self.previous_trend_ma is not None
        )
        if ready:
            price_crossed_up = self.previous_close <= self.previous_price_ma and close > current_price_ma
            rsi_crossed_up = self.previous_rsi <= self.previous_trend_ma and current_rsi > current_trend_ma
            price_crossed_down = self.previous_close >= self.previous_price_ma and close < current_price_ma
            rsi_crossed_down = self.previous_rsi >= self.previous_trend_ma and current_rsi < current_trend_ma
            if price_crossed_up and rsi_crossed_up:
                result = "ENTER"
            elif price_crossed_down and rsi_crossed_down:
                result = "EXIT"

        self.previous_close = close
        self.previous_price_ma = current_price_ma
        self.previous_rsi = current_rsi
        self.previous_trend_ma = current_trend_ma
        return result


def protective_prices(entry_price: float, stop_loss_pct: float, take_profit_pct: float) -> tuple[float, float]:
    """Return the long stop and take-profit prices from the average entry."""
    if entry_price <= 0.0:
        raise ValueError("Entry price must be positive")
    if stop_loss_pct <= 0.0 or take_profit_pct <= 0.0:
        raise ValueError("Protective percentages must be positive")
    return (
        entry_price * (1.0 - stop_loss_pct / 100.0),
        entry_price * (1.0 + take_profit_pct / 100.0),
    )


class RsiMaMultiTimeframeStrategyConfig(StrategyConfig, frozen=True):
    """FMZ 429393 source-input and execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    rsi_length: PositiveInt = 9
    rsi_mid_level: PositiveInt = 50
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    price_ma_length: PositiveInt = 3
    trend_ma_length: PositiveInt = 21
    with_ma_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 15.0
    quantity: PositiveFloat = 0.001
    warmup_days: PositiveInt = 4


class RsiMaMultiTimeframeStrategy(Strategy):
    """Trade the default long-only combined RSI and price crossover signal."""

    def __init__(self, config: RsiMaMultiTimeframeStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()

    def _new_signal(self) -> RsiMaMultiTimeframeSignal:
        """Return empty signal state for startup and engine resets."""
        return RsiMaMultiTimeframeSignal(
            rsi_length=self.config.rsi_length,
            trend_ma_length=self.config.trend_ma_length,
            with_ma_length=self.config.with_ma_length,
        )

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
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        action = self.signal.update(bar.close.as_double())
        if not allow_orders or action is None or self._has_pending_orders():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if action == "ENTER" and not is_long:
            self._enter_long()
        elif action == "EXIT" and is_long:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _has_pending_orders(self) -> bool:
        """Return whether an entry or signal-exit order is still active."""
        open_orders = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight_orders = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return any("PROTECTIVE" not in (order.tags or []) for order in [*open_orders, *inflight_orders])

    def _enter_long(self) -> None:
        """Submit the source strategy's single long entry."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(self.config.quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Configured order quantity is below the minimum: {self.config.quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            tags=["ENTRY"],
        )
        self.submit_order(order)

    def on_position_opened(self, event: PositionOpened) -> None:
        """Place stop and take-profit orders from the actual average fill price."""
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        stop_value, take_value = protective_prices(
            event.avg_px_open,
            self.config.stop_loss_pct,
            self.config.take_profit_pct,
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.quantity,
            trigger_price=self.instrument.make_price(stop_value),
            reduce_only=True,
            tags=["PROTECTIVE", "STOP_LOSS"],
        )
        take_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.quantity,
            price=self.instrument.make_price(take_value),
            reduce_only=True,
            tags=["PROTECTIVE", "TAKE_PROFIT"],
        )
        self.submit_order(stop_order)
        self.submit_order(take_order)

    def on_position_closed(self, event: PositionClosed) -> None:
        """Cancel the remaining protective sibling after an exit fills."""
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
