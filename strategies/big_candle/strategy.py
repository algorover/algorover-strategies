from __future__ import annotations

from collections import deque
from datetime import timedelta
import math
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


PositionSide = Literal[-1, 0, 1]


class WilderRma:
    """Pine-compatible Wilder average seeded with a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceEma:
    """Pine-compatible EMA seeded after one complete simple-average window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceAdx:
    """Calculate Pine DMI ADX with independent DI and smoothing periods."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        smoothed_tr = self._tr.update(true_range)

        if self._previous_high is not None and self._previous_low is not None:
            up = high - self._previous_high
            down = self._previous_low - low
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if smoothed_tr and plus_rma is not None and minus_rma is not None:
                plus = 100.0 * plus_rma / smoothed_tr
                minus = 100.0 * minus_rma / smoothed_tr
                total = plus + minus
                dx = 100.0 * abs(plus - minus) / (total if total else 1.0)
                self.value = self._adx.update(dx)

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.value = None


class SourceSupertrend:
    """Reproduce Pine SuperTrend and its minus-one bullish direction."""

    def __init__(self, factor: float, atr_period: int) -> None:
        self.factor = factor
        self._atr = WilderRma(atr_period)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self.value: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        atr = self._atr.update(true_range)
        if atr is None:
            self._previous_close = close
            return

        midpoint = (high + low) / 2.0
        upper = midpoint + self.factor * atr
        lower = midpoint - self.factor * atr
        if self._previous_lower is not None and self._previous_close is not None:
            if lower <= self._previous_lower and self._previous_close >= self._previous_lower:
                lower = self._previous_lower
        if self._previous_upper is not None and self._previous_close is not None:
            if upper >= self._previous_upper and self._previous_close <= self._previous_upper:
                upper = self._previous_upper

        if self.direction is None:
            direction = -1
        elif self.value == self._previous_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        self.direction = direction
        self.value = lower if direction == -1 else upper
        self._previous_upper = upper
        self._previous_lower = lower
        self._previous_close = close

    def reset(self) -> None:
        self._atr.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self.value = None
        self.direction = None


def big_candle_signal(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    volume: float,
    average_range: float,
    average_volume: float,
    ema: float,
    adx: float,
    supertrend_direction: int,
) -> PositionSide:
    """Return one for long, minus one for short, or zero for no signal."""
    common = high - low > average_range and 30.0 < adx < 50.0 and volume > average_volume
    if common and close > open_price and close > ema and supertrend_direction == -1:
        return 1
    if common and close < open_price and close < ema and supertrend_direction == 1:
        return -1
    return 0


def exit_triggered(
    *,
    side: PositionSide,
    average_price: float,
    high: float,
    low: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    tick_size: float,
) -> bool:
    """Return whether the bar reached a tick-rounded source exit level."""
    stop_ticks = math.floor(stop_loss_pct / 100.0 * average_price / tick_size + 0.5)
    profit_ticks = math.floor(take_profit_pct / 100.0 * average_price / tick_size + 0.5)
    stop_distance = stop_ticks * tick_size
    profit_distance = profit_ticks * tick_size
    if side == 1:
        return low <= average_price - stop_distance or high >= average_price + profit_distance
    if side == -1:
        return high >= average_price + stop_distance or low <= average_price - profit_distance
    return False


class BigCandleConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 375951."""

    instrument_id: InstrumentId
    bar_type: BarType
    multiplier: PositiveFloat = 1.8
    lookback: PositiveInt = 120
    di_length: PositiveInt = 7
    adx_smoothing: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 9.0
    take_profit_pct: PositiveFloat = 1.3
    ema_period: PositiveInt = 50
    volume_lookback: PositiveInt = 200
    volume_multiplier: PositiveFloat = 1.5
    supertrend_factor: PositiveFloat = 2.0
    supertrend_period: PositiveInt = 10
    warmup_days: PositiveInt = 10
    trade_start_ns: PositiveInt = 1
    max_total_exposure_fraction: PositiveFloat = 1.0


class BigCandleStrategy(Strategy):
    """Trade source big-candle signals with symmetric percentage exits."""

    def __init__(self, config: BigCandleConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.adx = SourceAdx(config.di_length, config.adx_smoothing)
        self.supertrend = SourceSupertrend(config.supertrend_factor, config.supertrend_period)
        self._ranges: deque[float] = deque(maxlen=config.lookback)
        self._volumes: deque[float] = deque(maxlen=config.volume_lookback)
        self.ema = SourceEma(config.ema_period)
        self._pending_side: PositionSide = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._ranges.append(high - low)
        self._volumes.append(volume)
        average_range = (
            sum(self._ranges) / self.config.lookback * self.config.multiplier
            if len(self._ranges) == self.config.lookback
            else None
        )
        average_volume = (
            sum(self._volumes)
            / self.config.volume_lookback
            * self.config.multiplier
            * self.config.volume_multiplier
            if len(self._volumes) == self.config.volume_lookback
            else None
        )

        ema = self.ema.update(close)
        self.adx.update(high, low, close)
        self.supertrend.update(high, low, close)

        exited = False
        side = self._current_side()
        average_price = self._position_average_price()
        if allow_orders and side != 0 and average_price is not None:
            exited = exit_triggered(
                side=side,
                average_price=average_price,
                high=high,
                low=low,
                stop_loss_pct=self.config.stop_loss_pct,
                take_profit_pct=self.config.take_profit_pct,
                tick_size=self.instrument.price_increment.as_double(),
            )
            if exited:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

        ready = average_range is not None and average_volume is not None and ema is not None
        ready = ready and self.adx.value is not None
        ready = ready and self.supertrend.direction is not None
        if allow_orders and self._process_pending_side(close):
            return
        if allow_orders and ready and not exited:
            assert average_range is not None
            assert average_volume is not None
            assert self.adx.value is not None
            assert self.supertrend.direction is not None
            target = big_candle_signal(
                open_price=open_price,
                high=high,
                low=low,
                close=close,
                volume=volume,
                average_range=average_range,
                average_volume=average_volume,
                ema=ema,
                adx=self.adx.value,
                supertrend_direction=self.supertrend.direction,
            )
            self._submit_market_target(target, close)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_positions(self):
        """Return the strategy-owned open positions for the configured instrument."""
        return self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )

    def _position_average_price(self) -> float | None:
        positions = self._open_positions()
        if not positions:
            return None
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if total_quantity == 0.0:
            return None
        return sum(
            position.avg_px_open * position.quantity.as_double() for position in positions
        ) / total_quantity

    def _open_quantity(self) -> float:
        return sum(position.quantity.as_double() for position in self._open_positions())

    def _target_quantity(self, close: float):
        """Size using current equity and the shared managed exposure guard."""
        assert self.instrument is not None
        if close <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="big-candle",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="big-candle",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _enter(self, target: PositionSide, close: float) -> None:
        quantity = self._target_quantity(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _submit_market_target(self, target: PositionSide, close: float) -> None:
        """Submit source entries while respecting one same-direction entry."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        assert self.instrument is not None
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pending_side = target
            return
        self._enter(target, close)

    def _process_pending_side(self, close: float) -> bool:
        if not self._pending_side or self._current_side() != 0:
            return False
        pending_side = self._pending_side
        self._pending_side = 0
        self._enter(pending_side, close)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.adx.reset()
        self.supertrend.reset()
        self.ema.reset()
        self._ranges.clear()
        self._volumes.clear()
        self._pending_side = 0
