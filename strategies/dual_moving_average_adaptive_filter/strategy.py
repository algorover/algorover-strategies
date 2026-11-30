from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-adaptive-filter"

class SmaState:
    """Calculate a simple moving average from completed values."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)


class EmaState:
    """Calculate a Pine-style EMA seeded with a simple moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
        else:
            alpha = 2.0 / (self._period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


def weighted_moving_average(values: list[float]) -> float:
    """Return the linearly weighted mean used by Pine moving averages."""
    denominator = len(values) * (len(values) + 1) / 2.0
    return sum((index + 1) * value for index, value in enumerate(values)) / denominator


class HmaState:
    """Calculate a Hull moving average using completed closes."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._half_period = max(1, period // 2)
        self._root_period = max(1, int(round(sqrt(period))))
        self._prices: deque[float] = deque(maxlen=period)
        self._raw_values: deque[float] = deque(maxlen=self._root_period)

    def update(self, value: float) -> float | None:
        self._prices.append(value)
        if len(self._prices) < self._period:
            return None
        prices = list(self._prices)
        half = weighted_moving_average(prices[-self._half_period :])
        full = weighted_moving_average(prices)
        self._raw_values.append(2.0 * half - full)
        if len(self._raw_values) < self._root_period:
            return None
        return weighted_moving_average(list(self._raw_values))


class WilliamsRState:
    """Calculate Williams %R from the source high and low windows."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        if highest == lowest:
            return None
        return 100.0 * (close - highest) / (highest - lowest)


def source_signals(
    *,
    open_price: float,
    close: float,
    previous_close: float,
    previous_high: float,
    previous_low: float,
    xma: float,
    smoothed_xma: float,
    percent_r: float,
    previous_percent_r: tuple[float, float, float],
    hma: float,
    previous_hma: float,
    ema_values: tuple[float, float, float, float],
    previous_daily_close: float | None,
    run_up_threshold_pct: float,
) -> tuple[bool, bool]:
    """Return the source long-entry and long-exit conditions."""
    p1, p2, p3 = previous_percent_r
    rising_overbought = percent_r > p1 > p2 > p3 and percent_r > -20.0 and p1 > -20.0
    previous_run_up = (previous_high - previous_low) / previous_low * 100.0
    valid_entry = previous_run_up <= run_up_threshold_pct
    ema20, ema30, ema40, ema50 = ema_values
    ema_condition = ema20 > ema30 > ema40 > ema50 and close > ema20
    alternate_branch = (
        xma > smoothed_xma
        and previous_daily_close is not None
        and close < previous_daily_close * 0.018
        and hma > previous_hma
        and ema_condition
    )
    primary_branch = close > xma and close > smoothed_xma and close > open_price and close > previous_close
    entry = (primary_branch or alternate_branch) and rising_overbought and valid_entry
    exit_long = close < xma and close < smoothed_xma or xma < smoothed_xma or percent_r < -80.0
    return entry, exit_long


class DualMovingAverageAdaptiveFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 100
    smoothed_ma_length: PositiveInt = 200
    swing_lookback: PositiveInt = 20
    hma_length: PositiveInt = 70
    ignore_n_candles: int = 1
    run_up_threshold_pct: float = 0.5
    williams_length: PositiveInt = 14
    warmup_days: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 1_000_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.078


class DualMovingAverageAdaptiveFilter(Strategy):
    """Long-only dual-average trend strategy with source filters.

    The second plotted average is an SMA of the first SMA, despite its EMA
    label in the source. Swing levels and daily extremes are not calculated
    because the source does not use them in either trading condition.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-BTC order maps to ``order_fraction``).
    The added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar low
    breaches the percentage below the actual average entry price, then latches (cancel
    open orders, keep closing) until flat with nothing pending; no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: DualMovingAverageAdaptiveFilterConfig) -> None:
        super().__init__(config)
        if config.ignore_n_candles < 0:
            raise ValueError("ignore_n_candles must be non-negative")
        if config.run_up_threshold_pct < 0.0:
            raise ValueError("run_up_threshold_pct must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SmaState(int(config.ma_length))
        self._smoothed_ma = SmaState(int(config.smoothed_ma_length))
        self._hma = HmaState(int(config.hma_length))
        self._williams = WilliamsRState(int(config.williams_length))
        self._emas = [EmaState(period) for period in (20, 30, 40, 50)]
        history_size = max(4, int(config.ignore_n_candles) + 1)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._percent_r_history: deque[float] = deque(maxlen=3)
        self._previous_bar: tuple[float, float] | None = None
        self._previous_hma: float | None = None
        self._day_number: int | None = None
        self._current_daily_close: float | None = None
        self._previous_daily_close: float | None = None
        self._exit_pending = False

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_daily_close(bar.ts_event, close)

        xma = self._ma.update(close)
        smoothed_xma = self._smoothed_ma.update(xma) if xma is not None else None
        hma = self._hma.update(close)
        percent_r = self._williams.update(high, low, close)
        ema_values = tuple(ema.update(close) for ema in self._emas)
        prior_close_available = len(self._closes) > int(self.config.ignore_n_candles) - 1

        ready = (
            xma is not None
            and smoothed_xma is not None
            and hma is not None
            and self._previous_hma is not None
            and percent_r is not None
            and len(self._percent_r_history) == 3
            and self._previous_bar is not None
            and len(self._closes) >= 1
            and prior_close_available
            and all(value is not None for value in ema_values)
        )
        exit_in_progress = trade and self._risk_step(low)
        if ready and trade and not exit_in_progress and not self._has_pending():
            previous_high, previous_low = self._previous_bar
            entry, exit_long = source_signals(
                open_price=open_price,
                close=close,
                previous_close=self._closes[-1],
                previous_high=previous_high,
                previous_low=previous_low,
                xma=xma,
                smoothed_xma=smoothed_xma,
                percent_r=percent_r,
                previous_percent_r=tuple(reversed(self._percent_r_history)),
                hma=hma,
                previous_hma=self._previous_hma,
                ema_values=ema_values,
                previous_daily_close=self._previous_daily_close,
                run_up_threshold_pct=float(self.config.run_up_threshold_pct),
            )
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            if is_long and exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long and entry:
                self._enter_long(close)

        self._closes.append(close)
        self._previous_bar = (high, low)
        if percent_r is not None:
            self._percent_r_history.append(percent_r)
        if hma is not None:
            self._previous_hma = hma

    def _update_daily_close(self, timestamp_ns: int, close: float) -> None:
        day_number = timestamp_ns // 86_400_000_000_000
        if self._day_number is not None and day_number != self._day_number:
            self._previous_daily_close = self._current_daily_close
        self._day_number = day_number
        self._current_daily_close = close

    def _risk_step(self, low: float) -> bool:
        """Run the loss exit and latch; return True while an exit is in progress."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and self._stop_hit(low):
            self._exit_pending = True
        if self._exit_pending:
            return self._latch_exit(is_long)
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float):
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
