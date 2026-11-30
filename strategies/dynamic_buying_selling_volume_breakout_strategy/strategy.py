from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-buying-selling-volume-breakout-strategy"


def _stop_breached(
    avg_entry: float | None, high: float, low: float, stop_loss_pct: float, *, is_long: bool,
) -> bool:
    """Loss exit from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry * (100.0 + stop_loss_pct)


class DynamicBuyingSellingVolumeBreakoutStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    volume_timeframe_minutes: PositiveInt = 60
    allow_long: bool = True
    allow_short: bool = False
    bb_length: PositiveInt = 20
    bb_stddev: PositiveFloat = 2.0
    long_tp_multiplier: PositiveFloat = 100.0
    long_sl_multiplier: PositiveFloat = 1.0
    short_tp_multiplier: PositiveFloat = 100.0
    short_sl_multiplier: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _RollingPopulationStats:
    """Fixed-size rolling mean and population deviation."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    def update(self, value: float) -> tuple[float, float] | None:
        """Return the current mean and population deviation when ready."""
        self.values.append(value)
        if not self.initialized:
            return None
        mean = sum(self.values) / self.period
        variance = sum((item - mean) ** 2 for item in self.values) / self.period
        return mean, sqrt(variance)

    def reset(self) -> None:
        self.values.clear()


@dataclass(frozen=True)
class _VolumeSignal:
    minus: float
    upper: float | None
    buy_dominant: bool
    sell_dominant: bool


@dataclass(frozen=True)
class _DailySignal:
    long_signal: bool
    short_signal: bool
    high: float
    low: float
    close: float
    atr_percent: float | None


class _SignalEngine:
    """Aggregate hourly bars and emit one signal per completed UTC day."""

    def __init__(self, bb_length: int, bb_stddev: float) -> None:
        self.bb_stddev = bb_stddev
        self.volume_stats = _RollingPopulationStats(bb_length)
        self.atr_values: deque[float] = deque(maxlen=14)
        self.current_day: date | None = None
        self.daily_high: float | None = None
        self.daily_low: float | None = None
        self.daily_close: float | None = None
        self.previous_daily_close: float | None = None
        self.last_volume_signal: _VolumeSignal | None = None
        self.week_key: tuple[int, int] | None = None
        self.week_price_volume = 0.0
        self.week_volume = 0.0

    def update(
        self,
        *,
        bar_day: date,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> _DailySignal | None:
        """Consume an hourly bar and return the prior day signal at rollover."""
        completed = None
        if self.current_day is not None and bar_day != self.current_day:
            completed = self._finalize_day()
            self._start_day(bar_day)
        elif self.current_day is None:
            self._start_day(bar_day)

        week_key = bar_day.isocalendar()[:2]
        if week_key != self.week_key:
            self.week_key = week_key
            self.week_price_volume = 0.0
            self.week_volume = 0.0

        typical_price = (high + low + close) / 3.0
        self.week_price_volume += typical_price * volume
        self.week_volume += volume
        self.daily_high = high if self.daily_high is None else max(self.daily_high, high)
        self.daily_low = low if self.daily_low is None else min(self.daily_low, low)
        self.daily_close = close
        self.last_volume_signal = self._update_volume_signal(high, low, close, volume)
        return completed

    def _start_day(self, bar_day: date) -> None:
        self.current_day = bar_day
        self.daily_high = None
        self.daily_low = None
        self.daily_close = None
        self.last_volume_signal = None

    def _update_volume_signal(self, high: float, low: float, close: float, volume: float) -> _VolumeSignal:
        if high == low or volume <= 0.0:
            return _VolumeSignal(0.0, None, False, False)
        buying_volume = volume * (close - low) / (high - low)
        selling_volume = volume * (high - close) / (high - low)
        buy_dominant = buying_volume > selling_volume
        sell_dominant = selling_volume > buying_volume
        if buy_dominant:
            minus = buying_volume - selling_volume
        elif sell_dominant:
            minus = selling_volume - buying_volume
        else:
            minus = -(buying_volume + selling_volume)
        stats = self.volume_stats.update(minus)
        upper = None if stats is None else stats[0] + self.bb_stddev * stats[1]
        return _VolumeSignal(minus, upper, buy_dominant, sell_dominant)

    def _finalize_day(self) -> _DailySignal:
        assert self.daily_high is not None
        assert self.daily_low is not None
        assert self.daily_close is not None
        volume_signal = self.last_volume_signal
        weekly_vwap = self.week_price_volume / self.week_volume if self.week_volume > 0.0 else None

        atr_percent = None
        if self.previous_daily_close is not None:
            true_range = max(
                self.daily_high - self.daily_low,
                abs(self.daily_high - self.previous_daily_close),
                abs(self.daily_low - self.previous_daily_close),
            )
            self.atr_values.append(true_range * 100.0 / self.daily_close)
            if len(self.atr_values) == 14:
                atr_percent = sum(self.atr_values) / 14.0

        breakout = volume_signal is not None and volume_signal.upper is not None and volume_signal.minus > volume_signal.upper
        long_signal = bool(
            breakout
            and volume_signal is not None
            and volume_signal.buy_dominant
            and weekly_vwap is not None
            and self.daily_close > weekly_vwap
        )
        short_signal = bool(
            breakout
            and volume_signal is not None
            and volume_signal.sell_dominant
            and weekly_vwap is not None
            and self.daily_close < weekly_vwap
        )
        result = _DailySignal(
            long_signal=long_signal,
            short_signal=short_signal,
            high=self.daily_high,
            low=self.daily_low,
            close=self.daily_close,
            atr_percent=atr_percent,
        )
        self.previous_daily_close = self.daily_close
        return result

    def reset(self) -> None:
        self.volume_stats.reset()
        self.atr_values.clear()
        self.current_day = None
        self.daily_high = None
        self.daily_low = None
        self.daily_close = None
        self.previous_daily_close = None
        self.last_volume_signal = None
        self.week_key = None
        self.week_price_volume = 0.0
        self.week_volume = 0.0


class DynamicBuyingSellingVolumeBreakoutStrategy(Strategy):
    """Daily breakout decisions derived from hourly volume and weekly VWAP.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite daily signal closes the open position
    reduce-only first and opens the new side only in ``on_position_closed`` once the
    account is flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) is checked on every completed hourly bar from the actual average entry
    price, for longs and shorts, and latches (cancel open orders, keep closing reduce-only)
    until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed trade_size mapped to
    order_fraction), stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DynamicBuyingSellingVolumeBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = _SignalEngine(config.bb_length, config.bb_stddev)
        self._long_take_profit: float | None = None
        self._long_stop_loss: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, tuple[float | None, float | None], float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if self.config.volume_timeframe_minutes != 60:
            self.log.error("Only the source 60-minute volume timeframe is supported")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        daily = self._update_signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if daily is None:
            return
        if self._has_pending():
            return

        if is_long:
            exit_for_risk = self._long_exit_triggered(daily)
            if daily.short_signal or exit_for_risk:
                if daily.short_signal and self.config.allow_short:
                    self._deferred_entry = (OrderSide.SELL, (None, None), daily.close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short:
            if daily.long_signal:
                if self.config.allow_long:
                    self._deferred_entry = (OrderSide.BUY, self._long_levels(daily), daily.close)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if daily.long_signal and self.config.allow_long:
            self._submit_entry(OrderSide.BUY, self._long_levels(daily), daily.close)
        elif daily.short_signal and self.config.allow_short:
            self._submit_entry(OrderSide.SELL, (None, None), daily.close)

    def on_position_closed(self, event) -> None:
        """Submit an opposite entry only after the existing position closes."""
        self._long_take_profit = None
        self._long_stop_loss = None
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, levels, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_entry(side, levels, price)

    def _update_signals(self, bar: Bar) -> _DailySignal | None:
        timestamp = self.clock.utc_now() if bar.ts_event == 0 else bar.ts_event
        if isinstance(timestamp, int):
            from datetime import datetime
            from datetime import timezone

            bar_day = datetime.fromtimestamp(timestamp / 1_000_000_000, tz=timezone.utc).date()
        else:
            bar_day = timestamp.date()
        return self.signals.update(
            bar_day=bar_day,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
        )

    def _long_levels(self, daily: _DailySignal) -> tuple[float | None, float | None]:
        if daily.atr_percent is None:
            return None, None
        take_profit = daily.close + daily.close * daily.atr_percent * self.config.long_tp_multiplier / 100.0
        stop_loss = daily.close - daily.close * daily.atr_percent * self.config.long_sl_multiplier / 100.0
        return take_profit, stop_loss

    def _long_exit_triggered(self, daily: _DailySignal) -> bool:
        take_profit_hit = self._long_take_profit is not None and (
            daily.close > self._long_take_profit or daily.high > self._long_take_profit
        )
        stop_loss_hit = self._long_stop_loss is not None and (
            daily.close < self._long_stop_loss or daily.low < self._long_stop_loss
        )
        return take_profit_hit or stop_loss_hit

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
            is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(
        self,
        side: OrderSide,
        levels: tuple[float | None, float | None],
        price: float,
    ) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._long_take_profit, self._long_stop_loss = levels
        self.submit_order(order)
        return True

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self._long_take_profit = None
        self._long_stop_loss = None
        self._exit_pending = False
        self._deferred_entry = None
