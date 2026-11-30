from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _ChandelierSignal:
    """Return structure for one completed bar update."""

    direction: int
    changed: bool
    atr_distance: float | None


class _ChandelierExit:
    """Calculate Pine-compatible ATR stops and direction changes."""

    def __init__(self, *, atr_period: int, atr_multiplier: float, use_close: bool) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_close = use_close
        self._highs: deque[float] = deque(maxlen=atr_period)
        self._lows: deque[float] = deque(maxlen=atr_period)
        self._closes: deque[float] = deque(maxlen=atr_period)
        self._true_ranges: list[float] = []
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1

    def update(self, *, high: float, low: float, close: float) -> _ChandelierSignal:
        true_range = self._true_range(high=high, low=low)
        self._update_atr(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        changed = False
        atr_distance: float | None = None
        if self._atr is not None and len(self._closes) == self.atr_period:
            atr_distance = self.atr_multiplier * self._atr
            highest = max(self._closes) if self.use_close else max(self._highs)
            lowest = min(self._closes) if self.use_close else min(self._lows)
            raw_long_stop = highest - atr_distance
            raw_short_stop = lowest + atr_distance
            previous_long_stop = self._long_stop if self._long_stop is not None else raw_long_stop
            previous_short_stop = (
                self._short_stop if self._short_stop is not None else raw_short_stop
            )

            long_stop = raw_long_stop
            short_stop = raw_short_stop
            if self._previous_close is not None and self._previous_close > previous_long_stop:
                long_stop = max(raw_long_stop, previous_long_stop)
            if self._previous_close is not None and self._previous_close < previous_short_stop:
                short_stop = min(raw_short_stop, previous_short_stop)

            previous_direction = self._direction
            if close > previous_short_stop:
                self._direction = 1
            elif close < previous_long_stop:
                self._direction = -1
            changed = self._direction != previous_direction
            self._long_stop = long_stop
            self._short_stop = short_stop

        self._previous_close = close
        return _ChandelierSignal(
            direction=self._direction,
            changed=changed,
            atr_distance=atr_distance,
        )

    def _true_range(self, *, high: float, low: float) -> float:
        if self._previous_close is None:
            return high - low
        return max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )

    def _update_atr(self, true_range: float) -> None:
        if self._atr is not None:
            self._atr = (self._atr * (self.atr_period - 1) + true_range) / self.atr_period
            return
        self._true_ranges.append(true_range)
        if len(self._true_ranges) == self.atr_period:
            self._atr = sum(self._true_ranges) / self.atr_period

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._atr = None
        self._long_stop = None
        self._short_stop = None
        self._direction = 1


def _bracket_prices(
    *,
    side: OrderSide,
    entry_price: float,
    atr_distance: float,
    risk_reward_ratio: int,
) -> tuple[float, float]:
    """Return the stop-loss and take-profit prices for an entry."""

    reward_distance = atr_distance * risk_reward_ratio
    if side == OrderSide.BUY:
        return entry_price - atr_distance, entry_price + reward_distance
    return entry_price + atr_distance, entry_price - reward_distance


class ChandelierExitDynamicStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 22
    atr_multiplier: PositiveFloat = 3.0
    use_close: bool = True
    risk_reward_ratio: PositiveInt = 1
    warmup_days: PositiveInt = 2
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0



class ChandelierExitDynamicStop(Strategy):
    """Trade Chandelier Exit direction flips with ATR brackets.

    The signal uses completed one-hour bars. A direction flip opens one fixed-size
    position and freezes the current ATR distance for its stop and profit target.
    When both bracket levels occur in one bar, the stop is processed first.
    """

    def __init__(self, config: ChandelierExitDynamicStopConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicator = _ChandelierExit(
            atr_period=int(config.atr_period),
            atr_multiplier=float(config.atr_multiplier),
            use_close=bool(config.use_close),
        )
        self._position_side = 0
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        self._manage_bracket(high=bar.high.as_double(), low=bar.low.as_double())
        signal = self._update_signal(bar)
        if not signal.changed or signal.atr_distance is None or self._has_pending_orders():
            return

        side = OrderSide.BUY if signal.direction == 1 else OrderSide.SELL
        self._reverse_and_open(
            side=side,
            entry_price=bar.close.as_double(),
            atr_distance=signal.atr_distance,
        )

    def _update_signal(self, bar: Bar) -> _ChandelierSignal:
        return self._indicator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _manage_bracket(self, *, high: float, low: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._position_side = 0
            self._stop_price = None
            self._take_profit_price = None
            return
        if self._stop_price is None or self._take_profit_price is None:
            return

        stop_hit = low <= self._stop_price if is_long else high >= self._stop_price
        target_hit = high >= self._take_profit_price if is_long else low <= self._take_profit_price
        if stop_hit or target_hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._position_side = 0
            self._stop_price = None
            self._take_profit_price = None

    def _reverse_and_open(
        self,
        *,
        side: OrderSide,
        entry_price: float,
        atr_distance: float,
    ) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return

        quantity = self._qty(entry_price)
        if quantity is None or float(quantity) <= 0.0:
            return

        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._position_side = 1 if side == OrderSide.BUY else -1
        self._stop_price, self._take_profit_price = _bracket_prices(
            side=side,
            entry_price=entry_price,
            atr_distance=atr_distance,
            risk_reward_ratio=int(self.config.risk_reward_ratio),
        )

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
                strategy_slug="chandelier-exit-dynamic-stop", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chandelier-exit-dynamic-stop", instrument_id=str(self.config.instrument_id),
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
        self._indicator.reset()
        self._position_side = 0
        self._stop_price = None
        self._take_profit_price = None

        return True
