from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SignalResult(NamedTuple):
    """Return the persistent direction state and the current entry conditions."""

    cog_position: int
    hlv: int
    long_condition: bool
    short_condition: bool


def linear_regression_value(values: list[float], offset: int) -> float:
    """Match Pine ``linreg`` at the requested offset for one complete window."""

    count = len(values)
    if count == 0:
        raise ValueError("values must not be empty")
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    denominator = sum((index - mean_x) ** 2 for index in range(count))
    if denominator == 0.0:
        return mean_y
    slope = sum(
        (index - mean_x) * (value - mean_y)
        for index, value in enumerate(values)
    ) / denominator
    intercept = mean_y - slope * mean_x
    return intercept + slope * (count - 1 - offset)


def signal_conditions(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    regression: float,
    cog_percent: float,
    ema_roc: float,
    roc_percent: float,
    previous_cog_position: int,
    previous_hlv: int,
) -> SignalResult:
    """Apply the FMZ CoG, SSL, and ROC state transitions for one completed bar."""

    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = previous_hlv

    upper = regression + close * cog_percent / 100.0
    lower = regression - close * cog_percent / 100.0
    if close > upper:
        cog_position = 1
    elif close < lower:
        cog_position = -1
    else:
        cog_position = previous_cog_position

    if hlv < 0:
        ssl_up, ssl_down = sma_low, sma_high
    else:
        ssl_up, ssl_down = sma_high, sma_low
    moving = ema_roc > roc_percent / 2.0 or ema_roc < -roc_percent / 2.0
    return SignalResult(
        cog_position=cog_position,
        hlv=hlv,
        long_condition=cog_position == 1 or (ssl_up > ssl_down and moving),
        short_condition=cog_position == -1 or (ssl_up < ssl_down and moving),
    )


def stop_triggered(*, is_long: bool, stop_price: float | None, high: float, low: float) -> bool:
    """Return whether a completed bar crossed the active fixed stop price."""

    if stop_price is None:
        return False
    return low <= stop_price if is_long else high >= stop_price


class CenterOfGravitySslChannelTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable numeric FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_high_period: PositiveInt = 12
    sma_low_period: PositiveInt = 13
    cog_length: PositiveInt = 25
    cog_offset: int = 5
    cog_percent: float = 6.0
    roc_length: PositiveInt = 2
    roc_percent: PositiveFloat = 10.0
    atr_period: PositiveInt = 1
    atr_multiplier: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    initial_capital: float = 10000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3


class CenterOfGravitySslChannelTrendFollowing(Strategy):
    """Center of Gravity and SSL trend strategy with a signal-time ATR stop."""

    def __init__(self, config: CenterOfGravitySslChannelTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.cog_offset < 0:
            raise ValueError("cog_offset must be >= 0")
        if config.cog_percent < 0.0:
            raise ValueError("cog_percent must be >= 0")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.sma_high = SimpleMovingAverage(config.sma_high_period)
        self.sma_low = SimpleMovingAverage(config.sma_low_period)
        self.atr = AverageTrueRange(config.atr_period)
        history_size = max(config.cog_length, config.roc_length + 1)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._cog_position = 0
        self._hlv = 0
        self._ema_roc: float | None = None
        self._last_long_time = 0
        self._last_short_time = 0
        self._long_stop: float | None = None
        self._short_stop: float | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.sma_high.update_raw(high)
        self.sma_low.update_raw(low)
        self.atr.update_raw(high, low, close)
        self._closes.append(close)
        if not self._indicators_ready():
            return

        roc_base = list(self._closes)[-self.config.roc_length - 1]
        roc = 100.0 * (close - roc_base) / roc_base if roc_base != 0.0 else 0.0
        ema_period = max(1, self.config.roc_length // 2)
        alpha = 2.0 / (ema_period + 1.0)
        self._ema_roc = roc if self._ema_roc is None else alpha * roc + (1.0 - alpha) * self._ema_roc
        regression_values = list(self._closes)[-self.config.cog_length :]
        result = signal_conditions(
            close=close,
            sma_high=self.sma_high.value,
            sma_low=self.sma_low.value,
            regression=linear_regression_value(regression_values, self.config.cog_offset),
            cog_percent=float(self.config.cog_percent),
            ema_roc=self._ema_roc,
            roc_percent=float(self.config.roc_percent),
            previous_cog_position=self._cog_position,
            previous_hlv=self._hlv,
        )
        self._cog_position, self._hlv = result.cog_position, result.hlv
        previous_long_time = self._last_long_time
        previous_short_time = self._last_short_time
        if result.long_condition:
            self._last_long_time = bar.ts_event
        if result.short_condition:
            self._last_short_time = bar.ts_event
        long_signal = (
            self._last_long_time > self._last_short_time
            and previous_long_time <= previous_short_time
        )
        short_signal = (
            self._last_short_time > self._last_long_time
            and previous_short_time <= previous_long_time
        )
        if long_signal:
            self._long_stop = close - self.atr.value * float(self.config.atr_multiplier)
            self._short_stop = None
        elif short_signal:
            self._short_stop = close + self.atr.value * float(self.config.atr_multiplier)
            self._long_stop = None
        if trade:
            self._execute(
                close=close,
                high=high,
                low=low,
                long_condition=result.long_condition,
                short_condition=result.short_condition,
            )

    def _indicators_ready(self) -> bool:
        return (
            self.sma_high.initialized
            and self.sma_low.initialized
            and self.atr.initialized
            and len(self._closes) >= max(self.config.cog_length, self.config.roc_length + 1)
        )

    def _execute(
        self,
        *,
        close: float,
        high: float,
        low: float,
        long_condition: bool,
        short_condition: bool,
    ) -> None:
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        active_stop = self._long_stop if is_long else self._short_stop
        if (is_long or is_short) and stop_triggered(
            is_long=is_long,
            stop_price=active_stop,
            high=high,
            low=low,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # Pine evaluates the short entry after the long entry, so short wins if both are true.
        target_side = OrderSide.SELL if short_condition else OrderSide.BUY if long_condition else None
        if target_side is None:
            return
        already_target = (target_side == OrderSide.BUY and is_long) or (
            target_side == OrderSide.SELL and is_short
        )
        if already_target:
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(target_side, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=strategy_size_multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="center-of-gravity-ssl-channel-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="center-of-gravity-ssl-channel-trend-following", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.sma_high.reset()
        self.sma_low.reset()
        self.atr.reset()
        self._closes.clear()
        self._cog_position = self._hlv = 0
        self._ema_roc = None
        self._last_long_time = self._last_short_time = 0
        self._long_stop = self._short_stop = None
