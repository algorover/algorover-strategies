from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _SignalState:
    """Return structure produced after one completed bar is processed."""

    breakout_signal: float | None
    trend_signal: float | None
    previous_trend_signal: float | None
    trailing_signal: float | None
    stop_range: float | None
    annualized_volatility: float | None


class _TurtleTrendSignals:
    """Compute Pine-compatible signals from completed hourly bars."""

    def __init__(self, ema_length: int, breakout_length: int, trail_length: int) -> None:
        self._ema_length = ema_length
        self._slow_length = ema_length * 5
        self._breakout_length = breakout_length
        self._trail_length = trail_length
        history_size = max(breakout_length, trail_length)
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._ranges: deque[float] = deque(maxlen=14)
        self._changes_14: deque[float] = deque(maxlen=14)
        self._changes_252: deque[float] = deque(maxlen=252)
        self._previous_close: float | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._previous_trend_signal: float | None = None

    @staticmethod
    def _population_stdev(values: deque[float]) -> float:
        mean = sum(values) / len(values)
        return sqrt(sum((value - mean) ** 2 for value in values) / len(values))

    @staticmethod
    def _channel_signal(close: float, highs: list[float], lows: list[float]) -> float | None:
        upper = max(highs)
        lower = min(lows)
        width = upper - lower
        if width == 0.0:
            return None
        return 20.0 * (close - ((upper + lower) / 2.0)) / width

    @staticmethod
    def _next_ema(previous: float | None, value: float, length: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (length + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def update(self, high: float, low: float, close: float) -> _SignalState:
        breakout_signal = None
        trailing_signal = None
        if len(self._highs) >= self._breakout_length:
            breakout_signal = self._channel_signal(
                close,
                list(self._highs)[-self._breakout_length :],
                list(self._lows)[-self._breakout_length :],
            )
        if len(self._highs) >= self._trail_length:
            trailing_signal = self._channel_signal(
                close,
                list(self._highs)[-self._trail_length :],
                list(self._lows)[-self._trail_length :],
            )

        trend_signal = None
        annualized_volatility = None
        if self._previous_close is not None:
            self._fast_ema = self._next_ema(
                self._fast_ema,
                self._previous_close,
                self._ema_length,
            )
            self._slow_ema = self._next_ema(
                self._slow_ema,
                self._previous_close,
                self._slow_length,
            )
            change = close - self._previous_close
            self._changes_14.append(change)
            self._changes_252.append(change)
            if len(self._changes_252) == 252:
                deviation = self._population_stdev(self._changes_252)
                if deviation > 0.0:
                    trend_signal = 5.0 * (self._fast_ema - self._slow_ema) / deviation
            if len(self._changes_14) == 14:
                deviation = self._population_stdev(self._changes_14)
                if deviation > 0.0 and close > 0.0:
                    annualized_volatility = 100.0 * sqrt(365.0) * deviation / close

        self._ranges.append(high - low)
        stop_range = sum(self._ranges) / 14.0 if len(self._ranges) == 14 else None
        result = _SignalState(
            breakout_signal=breakout_signal,
            trend_signal=trend_signal,
            previous_trend_signal=self._previous_trend_signal,
            trailing_signal=trailing_signal,
            stop_range=stop_range,
            annualized_volatility=annualized_volatility,
        )
        self._highs.append(high)
        self._lows.append(low)
        self._previous_close = close
        self._previous_trend_signal = trend_signal
        return result

    def reset(self) -> None:
        self.__init__(self._ema_length, self._breakout_length, self._trail_length)


STRATEGY_SLUG = "dynamic-position-rebalancing-trend-tracking-system"


def volatility_size_multiplier(annual_risk_target_pct: float, annualized_volatility: float) -> float:
    """Source volatility targeting as a bounded multiplier of the managed order notional."""
    if annualized_volatility <= 0.0:
        return 0.0
    return min(1.0, float(annual_risk_target_pct) / annualized_volatility)


class DynamicPositionRebalancingTrendTrackingSystemConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 10
    breakout_length: PositiveInt = 20
    enable_long: bool = True
    enable_short: bool = True
    enable_trend: bool = False
    enable_breakout: bool = True
    stop_multiple: PositiveFloat = 2.0
    trail_length: PositiveInt = 10
    annual_risk_target_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 12
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicPositionRebalancingTrendTrackingSystem(Strategy):
    """Hourly breakout and EMA trend system with volatility-adjusted sizing.

    FMZ strategy 440077 uses prior-bar channels, prior-close EMAs, fixed ATR-like
    entry stops, and channel trailing exits. Market orders approximate Pine
    close processing after each completed external bar.

    Managed runtime (Strategy Refactor V3): the source ``max_leverage`` cap maps to
    ``leverage`` x ``order_fraction`` of ``initial_capital``; volatility targeting is
    the bounded ``strategy_size_multiplier`` min(1, annual_risk_target_pct /
    annualized volatility). Balance-based profit compounding is removed; the
    Runtime exposure cap uses current equity. A reversal closes reduce-only first
    and opens the new side only from ``on_position_closed`` once flat with no
    pending orders. The source range stop latches a reduce-only exit (cancel open
    orders, keep closing) until flat with nothing pending. After a restart an open
    position's range stop is rebuilt from ``avg_px_open`` and the current 14-bar
    range; without a strategy position record or a ready range it is latch-closed.
    """

    def __init__(self, config: DynamicPositionRebalancingTrendTrackingSystemConfig) -> None:
        super().__init__(config)
        if config.ema_length < 2:
            raise ValueError("ema_length must be at least 2")
        if config.breakout_length < 5:
            raise ValueError("breakout_length must be at least 5")
        if config.annual_risk_target_pct > 75.0:
            raise ValueError("annual_risk_target_pct must be no greater than 75")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _TurtleTrendSignals(
            int(config.ema_length),
            int(config.breakout_length),
            int(config.trail_length),
        )
        self._entry_price: float | None = None
        self._entry_stop_range: float | None = None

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        instrument_id = self.config.instrument_id
        self._deferred_entry = None
        net_position = float(self.portfolio.net_position(instrument_id))

        if net_position == 0.0 and not self._exit_pending:
            self._entry_price = None
            self._entry_stop_range = None
        if net_position != 0.0 and not self._exit_pending and not self._restore_stop(state):
            self._exit_pending = True
        if self._exit_pending or self._hard_stop_touched(net_position, high, low):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if net_position != 0.0:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
                self._entry_price = None
                self._entry_stop_range = None
            return
        if state.trailing_signal is not None:
            if net_position > 0.0 and state.trailing_signal <= -10.0:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if net_position < 0.0 and state.trailing_signal >= 10.0:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending() or state.annualized_volatility is None or state.stop_range is None:
            return

        direction = self._entry_direction(state)
        if direction == 0 or direction * net_position > 0.0:
            return
        multiplier = volatility_size_multiplier(
            float(self.config.annual_risk_target_pct), state.annualized_volatility,
        )
        if multiplier <= 0.0:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if net_position != 0.0:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close, state.stop_range, multiplier)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_entry(side, close, state.stop_range, multiplier)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop_range, multiplier = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._has_pending():
            return
        self._submit_entry(side, price, stop_range, multiplier)

    def _advance(self, bar: Bar, *, trade: bool) -> _SignalState | None:
        state = self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        return state if trade else None

    def _entry_direction(self, state: _SignalState) -> int:
        direction = 0
        if self.config.enable_trend and state.trend_signal is not None:
            previous = state.previous_trend_signal
            if self.config.enable_long and previous is not None:
                if state.trend_signal > 2.0 and previous < 2.0:
                    direction = 1
            if self.config.enable_short and previous is not None:
                if state.trend_signal < -1.0 and previous > -1.0:
                    direction = -1
        if self.config.enable_breakout and state.breakout_signal is not None:
            if self.config.enable_long and state.breakout_signal >= 10.0:
                direction = 1
            if self.config.enable_short and state.breakout_signal <= -10.0:
                direction = -1
        return direction

    def _submit_entry(
        self,
        side: OrderSide,
        entry_price: float,
        stop_range: float,
        size_multiplier: float,
    ) -> None:
        quantity = self._qty(entry_price, size_multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = entry_price
        self._entry_stop_range = stop_range

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _restore_stop(self, state: _SignalState) -> bool:
        """Rebuild the range stop after a restart; False requests a fail-safe latch close."""
        if self._entry_price is not None and self._entry_stop_range is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False  # net position without a strategy record
        avg_px = float(positions[0].avg_px_open or 0.0)
        stop_range = self._entry_stop_range if self._entry_stop_range is not None else state.stop_range
        if avg_px <= 0.0 or stop_range is None:
            return False
        self._entry_price = avg_px
        self._entry_stop_range = stop_range
        return True

    def _hard_stop_touched(self, net_position: float, high: float, low: float) -> bool:
        if self._entry_price is None or self._entry_stop_range is None:
            return False
        distance = self._entry_stop_range * float(self.config.stop_multiple)
        if net_position > 0.0:
            return low <= self._entry_price - distance
        if net_position < 0.0:
            return high >= self._entry_price + distance
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()
        self._entry_price = None
        self._entry_stop_range = None
