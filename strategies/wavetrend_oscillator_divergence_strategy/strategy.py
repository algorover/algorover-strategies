from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Deque

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    """Maintain Pine-compatible EMA state seeded from the first valid value."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("EMA period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class PineRma:
    """Maintain Pine's Wilder average with an SMA seed."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("RMA period must be positive")
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class WaveTrendState:
    """Calculate the execution-relevant WaveTrend and ATR series."""

    def __init__(self, channel_length: int, average_length: int, atr_period: int) -> None:
        self.esa = PineEma(channel_length)
        self.deviation = PineEma(channel_length)
        self.tci = PineEma(average_length)
        self.atr = PineRma(atr_period)
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, float | None]:
        """Return the current WT1 and ATR values after one completed bar."""
        typical_price = (high + low + close) / 3.0
        esa = self.esa.update(typical_price)
        deviation = self.deviation.update(abs(typical_price - esa))
        wt1 = self.tci.value
        if deviation > 0.0:
            channel_index = (typical_price - esa) / (0.015 * deviation)
            wt1 = self.tci.update(channel_index)

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        return wt1, self.atr.update(true_range)

    def reset(self) -> None:
        self.esa.reset()
        self.deviation.reset()
        self.tci.reset()
        self.atr.reset()
        self.previous_close = None


def divergence_signals(
    closes: list[float],
    wt1: float,
    previous_wt1: float,
) -> tuple[bool, bool]:
    """Return bullish and bearish flags for the source's two five-bar windows."""
    if len(closes) != 6:
        raise ValueError("Exactly six closes are required")
    current_window = closes[1:]
    previous_window = closes[:-1]
    bullish = (
        min(current_window) > min(previous_window)
        and wt1 < previous_wt1
        and closes[-1] > closes[-2]
    )
    bearish = (
        max(current_window) < max(previous_window)
        and wt1 > previous_wt1
        and closes[-1] < closes[-2]
    )
    return bullish, bearish


def risk_position_quantity(equity: float, risk_percentage: float, stop_distance: float) -> float:
    """Return source quantity from account equity and absolute stop distance."""
    if equity <= 0.0:
        raise ValueError("Equity must be positive")
    if risk_percentage <= 0.0:
        raise ValueError("Risk percentage must be positive")
    if stop_distance <= 0.0:
        raise ValueError("Stop distance must be positive")
    return equity * (risk_percentage / 100.0) / stop_distance


class WaveTrendOscillatorDivergenceConfig(StrategyConfig, frozen=True):
    """Configuration for the long-only WaveTrend divergence strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 10
    average_length: PositiveInt = 21
    overbought_level_1: float = 60.0
    overbought_level_2: float = 53.0
    oversold_level_1: float = -60.0
    oversold_level_2: float = -53.0
    risk_percentage: PositiveFloat = 1.0
    stop_loss_atr_multiplier: PositiveFloat = 1.5
    atr_period: PositiveInt = 14
    divergence_period: PositiveInt = 5
    warmup_days: PositiveInt = 60


class WaveTrendOscillatorDivergence(Strategy):
    """Preserve the completed daily-bar behavior of FMZ strategy 452745."""

    def __init__(self, config: WaveTrendOscillatorDivergenceConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.indicators = WaveTrendState(
            config.channel_length,
            config.average_length,
            config.atr_period,
        )
        self.closes: Deque[float] = deque(maxlen=config.divergence_period + 1)
        self.previous_wt1: float | None = None
        self.pending_stop_price: float | None = None
        self.entry_filled_quantity = 0.0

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
            self._update_series(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        wt1, atr = self._update_series(bar)
        if wt1 is None or atr is None or self.previous_wt1 is None:
            if wt1 is not None:
                self.previous_wt1 = wt1
            return
        if len(self.closes) != self.config.divergence_period + 1:
            self.previous_wt1 = wt1
            return

        bullish, bearish = divergence_signals(
            list(self.closes),
            wt1,
            self.previous_wt1,
        )
        self.previous_wt1 = wt1
        in_trade = self.portfolio.is_net_long(self.config.instrument_id)

        if bullish:
            stop_price = bar.low.as_double() - atr * self.config.stop_loss_atr_multiplier
            if in_trade:
                self._replace_stop(stop_price, self._open_quantity())
            elif not self._has_pending_orders():
                self._submit_entry(bar.close.as_double(), stop_price)

        if bearish and in_trade:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_series(self, bar: Bar) -> tuple[float | None, float | None]:
        close = bar.close.as_double()
        self.closes.append(close)
        return self.indicators.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _account_equity(self) -> float:
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            raise ValueError("Unable to resolve venue account")
        return account.balance_total(self.instrument.quote_currency).as_double()

    def _submit_entry(self, close: float, stop_price: float) -> None:
        assert self.instrument is not None
        try:
            raw_quantity = risk_position_quantity(
                self._account_equity(),
                self.config.risk_percentage,
                close - stop_price,
            )
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError as exc:
            self.log.warning(f"Unable to create entry order: {exc}")
            return

        self.pending_stop_price = stop_price
        self.entry_filled_quantity = 0.0
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _replace_stop(self, stop_price: float, raw_quantity: float) -> None:
        assert self.instrument is not None
        if raw_quantity <= 0.0 or stop_price <= 0.0:
            return
        self.cancel_all_orders(self.config.instrument_id)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
            trigger_price = self.instrument.make_price(stop_price)
        except ValueError as exc:
            self.log.warning(f"Unable to create stop order: {exc}")
            return
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=trigger_price,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_order_filled(self, event) -> None:
        if event.order_side == OrderSide.BUY and self.pending_stop_price is not None:
            self.entry_filled_quantity += event.last_qty.as_double()
            self._replace_stop(self.pending_stop_price, self.entry_filled_quantity)
            return
        if event.order_side == OrderSide.SELL:
            self.entry_filled_quantity = max(
                0.0,
                self.entry_filled_quantity - event.last_qty.as_double(),
            )
            if self.entry_filled_quantity == 0.0:
                self.pending_stop_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicators.reset()
        self.closes.clear()
        self.previous_wt1 = None
        self.pending_stop_price = None
        self.entry_filled_quantity = 0.0
