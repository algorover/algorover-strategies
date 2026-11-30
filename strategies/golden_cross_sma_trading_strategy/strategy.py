from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "golden-cross-sma-trading-strategy"


class GoldenCrossSmaTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_length: PositiveInt = 13
    long_sma_length: PositiveInt = 30
    gravitational_sma_length: PositiveInt = 200
    weeks_in_trend: PositiveInt = 1
    slope_factor: float = 0.01
    price_countback: int = 0
    run_sma: bool = True
    run_macd: bool = False
    stop_loss_pct: float = 12.0
    take_profit_pct: float = 25.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00076


class GoldenCrossSmaTradingStrategy(Strategy):
    """Hourly SMA crossover with weekly trend, slope, and optional MACD confirmation.

    The weekly series contains completed UTC calendar-week closes. Signal evaluation keeps
    Pine's seven-bar delay per configured trend week, despite the source comment calling it
    a day-based delay. Exit thresholds are derived from the actual average entry price.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source fixed 1-unit size maps to ``order_fraction`` at
    the benchmark-window median price. An opposite signal closes reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source stop/take-profit percentages are read from the cached
    position ``avg_px_open`` (restart safe) and trigger a latched exit: cancel open orders
    and keep closing reduce-only until flat with nothing pending. Same-bar conflicting
    buy and sell signals (only possible with both filters disabled) are ignored.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open exit thresholds and exit latch.
    """

    def __init__(self, config: GoldenCrossSmaTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.short_sma_length >= config.long_sma_length:
            raise ValueError("short_sma_length must be less than long_sma_length")
        if not 1 <= config.weeks_in_trend <= 5:
            raise ValueError("weeks_in_trend must be between 1 and 5")
        if config.slope_factor < 0:
            raise ValueError("slope_factor must be non-negative")
        if not 0 <= config.price_countback <= 5:
            raise ValueError("price_countback must be between 0 and 5")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct < 0:
            raise ValueError("take_profit_pct must be non-negative")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_sma = SimpleMovingAverage(int(config.short_sma_length))
        self._long_sma = SimpleMovingAverage(int(config.long_sma_length))
        self._gravitational_sma = SimpleMovingAverage(int(config.gravitational_sma_length))
        self._fast_ema = ExponentialMovingAverage(12)
        self._slow_ema = ExponentialMovingAverage(26)
        self._macd_signal = SimpleMovingAverage(9)
        self._short_values: deque[float] = deque(maxlen=3)
        self._long_values: deque[float] = deque(maxlen=3)
        self._macd_values: deque[float] = deque(maxlen=8)
        self._signal_values: deque[float] = deque(maxlen=8)
        self._bull_history: deque[bool] = deque(maxlen=36)
        self._bear_history: deque[bool] = deque(maxlen=36)
        self._completed_week_closes: deque[float] = deque(maxlen=5)
        self._weekly_series_values: deque[float] = deque(maxlen=7)
        self._active_week: tuple[int, int] | None = None
        self._active_week_last_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_threshold_touched(bar, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                self._advance(bar, trade=True)
                return
            is_long = is_short = in_position = False

        buy_signal, sell_signal = self._advance(bar, trade=True)
        if buy_signal == sell_signal:
            # No signal, or conflicting signals with both confirmations disabled.
            return
        side = OrderSide.BUY if buy_signal else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if self._has_pending():
            return
        if in_position:
            # Reverse only after the opposite position is actually closed.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._update_week(close, bar.ts_event)
        bull_trend, bear_trend = self._current_trends(close)
        self._bull_history.append(bull_trend)
        self._bear_history.append(bear_trend)

        previous_short = self._short_values[-1] if self._short_values else None
        previous_long = self._long_values[-1] if self._long_values else None
        self._short_sma.update_raw(close)
        self._long_sma.update_raw(close)
        self._gravitational_sma.update_raw(close)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)

        if self._fast_ema.initialized and self._slow_ema.initialized:
            macd = float(self._fast_ema.value) - float(self._slow_ema.value)
            self._macd_signal.update_raw(macd)
            self._macd_values.append(macd)
            if self._macd_signal.initialized:
                self._signal_values.append(float(self._macd_signal.value))

        if self._short_sma.initialized:
            self._short_values.append(float(self._short_sma.value))
        if self._long_sma.initialized:
            self._long_values.append(float(self._long_sma.value))

        if not trade or previous_short is None or previous_long is None:
            return False, False
        if len(self._short_values) < 3 or len(self._long_values) < 3:
            return False, False

        short_value = self._short_values[-1]
        long_value = self._long_values[-1]
        cross_up = previous_short <= previous_long and short_value > long_value
        cross_down = previous_short >= previous_long and short_value < long_value
        short_slope = abs(short_value - self._short_values[-3])
        long_slope = abs(long_value - self._long_values[-3])
        strong_slope = abs(short_slope - long_slope) > self.config.slope_factor

        delay = int(self.config.weeks_in_trend) * 7
        delayed_bear = len(self._bear_history) > delay and self._bear_history[-delay - 1]
        delayed_bull = len(self._bull_history) > delay and self._bull_history[-delay - 1]
        sma_buy = cross_up and strong_slope and delayed_bear
        sma_sell = cross_down and strong_slope and delayed_bull
        macd_buy, macd_sell = self._macd_signals(strong_slope, bear_trend, bull_trend)

        buy_signal = (sma_buy if self.config.run_sma else True) and (
            macd_buy if self.config.run_macd else True
        )
        sell_signal = (sma_sell if self.config.run_sma else True) and (
            macd_sell if self.config.run_macd else True
        )
        return buy_signal, sell_signal

    def _update_week(self, close: float, ts_event: int) -> None:
        event_time = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
        iso = event_time.isocalendar()
        week = (iso.year, iso.week)
        if self._active_week is not None and week != self._active_week:
            assert self._active_week_last_close is not None
            self._completed_week_closes.append(self._active_week_last_close)
            if self._weekly_series_values:
                self._weekly_series_values[-1] = self._active_week_last_close
            else:
                self._weekly_series_values.append(self._active_week_last_close)
        self._active_week = week
        self._active_week_last_close = close
        if self._completed_week_closes:
            self._weekly_series_values.append(self._completed_week_closes[-1])

    def _current_trends(self, close: float) -> tuple[bool, bool]:
        weeks = int(self.config.weeks_in_trend)
        if len(self._weekly_series_values) <= weeks:
            return False, False
        projected = list(self._weekly_series_values)
        selected = projected[-weeks - 1 : -1]
        bull = all(weekly_close < close for weekly_close in selected)
        bear = all(weekly_close > close for weekly_close in selected)
        return bull, bear

    def _macd_signals(
        self,
        strong_slope: bool,
        bear_trend: bool,
        bull_trend: bool,
    ) -> tuple[bool, bool]:
        offset = int(self.config.price_countback)
        needed = offset + 2
        if len(self._macd_values) < needed or len(self._signal_values) < needed:
            return False, False
        macd_now = self._macd_values[-offset - 1]
        macd_previous = self._macd_values[-offset - 2]
        signal_now = self._signal_values[-offset - 1]
        signal_previous = self._signal_values[-offset - 2]
        macd_buy = (
            signal_previous >= macd_previous
            and signal_now < macd_now
            and macd_now < 0
            and strong_slope
            and bear_trend
        )
        macd_sell = (
            macd_previous >= signal_previous
            and macd_now < signal_now
            and signal_now > 0
            and strong_slope
            and bull_trend
        )
        return macd_buy, macd_sell

    def _exit_threshold_touched(self, bar: Bar, *, is_long: bool) -> bool:
        """Check source stop/take-profit levels from the actual average entry (restart safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        stop = float(self.config.stop_loss_pct)
        take = float(self.config.take_profit_pct)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low * 100.0 <= entry * (100.0 - stop) or high * 100.0 >= entry * (100.0 + take)
        return high * 100.0 >= entry * (100.0 + stop) or low * 100.0 <= entry * (100.0 - take)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_sma.reset()
        self._long_sma.reset()
        self._gravitational_sma.reset()
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._macd_signal.reset()
        self._short_values.clear()
        self._long_values.clear()
        self._macd_values.clear()
        self._signal_values.clear()
        self._bull_history.clear()
        self._bear_history.clear()
        self._completed_week_closes.clear()
        self._weekly_series_values.clear()
        self._active_week = None
        self._active_week_last_close = None
        self._exit_pending = False
        self._deferred_entry = None
