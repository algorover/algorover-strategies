from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _MovingAverage:
    """Calculate Pine-compatible SMA, EMA, or WMA values from bar closes."""

    def __init__(self, length: int, average_type: str) -> None:
        if average_type not in {"SMA", "EMA", "WMA"}:
            raise ValueError("average_type must be SMA, EMA, or WMA")
        self.length = length
        self.average_type = average_type
        self._values: deque[float] = deque(maxlen=length)
        self._ema: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.length:
            return None

        if self.average_type == "SMA":
            return sum(self._values) / self.length
        if self.average_type == "WMA":
            denominator = self.length * (self.length + 1) / 2
            return sum(
                weight * item
                for weight, item in enumerate(self._values, start=1)
            ) / denominator

        if self._ema is None:
            self._ema = sum(self._values) / self.length
        else:
            alpha = 2.0 / (self.length + 1.0)
            self._ema = alpha * value + (1.0 - alpha) * self._ema
        return self._ema

    def reset(self) -> None:
        self._values.clear()
        self._ema = None


def _entry_signal(
    previous_close: float,
    previous_average: float,
    close: float,
    average: float,
    filter_average: float,
) -> int:
    """Return 1 for a filtered upward cross, -1 for downward, or 0."""
    if previous_close <= previous_average and close > average and close > filter_average:
        return 1
    if previous_close >= previous_average and close < average and close < filter_average:
        return -1
    return 0


def _exit_prices(
    side: int,
    close: float,
    previous_low: float,
    previous_high: float,
    take_profit_percent: float,
    use_dynamic_stop_loss: bool,
    dynamic_stop_loss_percent: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices for a new position."""
    if side == 1:
        take_profit = close * (1.0 + take_profit_percent / 100.0)
        stop_loss = (
            close * (1.0 - dynamic_stop_loss_percent / 100.0)
            if use_dynamic_stop_loss
            else previous_low
        )
    else:
        take_profit = close * (1.0 - take_profit_percent / 100.0)
        stop_loss = (
            close * (1.0 + dynamic_stop_loss_percent / 100.0)
            if use_dynamic_stop_loss
            else previous_high
        )
    return take_profit, stop_loss


class MovingAverageBreakoutFilterDynamicStopStrategyConfig(
    StrategyConfig,
    frozen=True,
    kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 14
    ma_type: str = "SMA"
    take_profit_percent: PositiveFloat = 1.0
    filter_ma_length: PositiveInt = 50
    filter_ma_type: str = "SMA"
    use_dynamic_stop_loss: bool = False
    dynamic_stop_loss_percent: PositiveFloat = 1.0
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class MovingAverageBreakoutFilterDynamicStopStrategy(Strategy):
    """Trade filtered close-to-average breakouts with bracket exits.

    FMZ strategy 458249 enters only while flat. A close crossing above or
    below the signal average must also be beyond the filter average in the
    same direction. Each entry has a fixed percentage take-profit and either
    a percentage stop or the previous bar's low or high.
    """

    def __init__(
        self,
        config: MovingAverageBreakoutFilterDynamicStopStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.ma_type not in {"SMA", "EMA", "WMA"}:
            raise ValueError("ma_type must be SMA, EMA, or WMA")
        if config.filter_ma_type not in {"SMA", "EMA", "WMA"}:
            raise ValueError("filter_ma_type must be SMA, EMA, or WMA")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._average = _MovingAverage(int(config.ma_length), config.ma_type)
        self._filter_average = _MovingAverage(
            int(config.filter_ma_length),
            config.filter_ma_type,
        )
        self._previous_close: float | None = None
        self._previous_average: float | None = None
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._in_position = False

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_close = self._previous_close
        previous_average = self._previous_average
        previous_low = self._previous_low
        previous_high = self._previous_high
        close, average, filter_average = self._update_state(bar)

        has_position = self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        has_pending_orders = self._has_pending_orders()
        if not has_position and not has_pending_orders:
            self._in_position = False

        if (
            average is None
            or filter_average is None
            or previous_close is None
            or previous_average is None
            or previous_low is None
            or previous_high is None
            or self._in_position
            or has_position
            or has_pending_orders
        ):
            return

        signal = _entry_signal(
            previous_close,
            previous_average,
            close,
            average,
            filter_average,
        )
        if signal == 0:
            return

        take_profit, stop_loss = _exit_prices(
            signal,
            close,
            previous_low,
            previous_high,
            float(self.config.take_profit_percent),
            self.config.use_dynamic_stop_loss,
            float(self.config.dynamic_stop_loss_percent),
        )
        self._submit_bracket(signal, take_profit, stop_loss)

    def _update_state(
        self,
        bar: Bar,
    ) -> tuple[float, float | None, float | None]:
        """Update averages and prior-bar state, returning current values."""
        close = bar.close.as_double()
        average = self._average.update(close)
        filter_average = self._filter_average.update(close)
        self._previous_close = close
        self._previous_average = average
        self._previous_low = bar.low.as_double()
        self._previous_high = bar.high.as_double()
        return close, average, filter_average

    def _has_pending_orders(self) -> bool:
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

    def _submit_bracket(
        self,
        signal: int,
        take_profit: float,
        stop_loss: float,
    ) -> None:
        """Submit a market entry with linked take-profit and stop orders."""
        assert self.instrument is not None
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        try:
            quantity = self.instrument.make_qty(float(self.config.trade_size))
            take_profit_price = self.instrument.make_price(take_profit)
            stop_loss_price = self.instrument.make_price(stop_loss)
        except ValueError:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=take_profit_price,
            tp_post_only=False,
            sl_trigger_price=stop_loss_price,
        )
        self._in_position = True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._average.reset()
        self._filter_average.reset()
        self._previous_close = None
        self._previous_average = None
        self._previous_low = None
        self._previous_high = None
        self._in_position = False
