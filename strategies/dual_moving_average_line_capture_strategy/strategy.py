from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-line-capture-strategy"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


def bollinger_bands(values: list[float], multiplier: float) -> tuple[float, float, float]:
    """Return Pine-compatible SMA bands using population standard deviation."""
    if not values:
        raise ValueError("Bollinger values must not be empty")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    deviation = sqrt(variance) * multiplier
    return mean, mean + deviation, mean - deviation


def crossed_above(previous_value: float, previous_level: float, value: float, level: float) -> bool:
    """Return whether a series crossed strictly above a moving level."""
    return value > level and previous_value <= previous_level


def crossed_below(previous_value: float, previous_level: float, value: float, level: float) -> bool:
    """Return whether a series crossed strictly below a moving level."""
    return value < level and previous_value >= previous_level


def bracket_prices(
    side: OrderSide,
    entry: float,
    rolling_high: float,
    rolling_low: float,
    target_factor: float,
) -> tuple[float, float]:
    """Return the source stop and risk-multiple target for one signal."""
    if side == OrderSide.BUY:
        stop = rolling_low
        return stop, entry + abs(entry - stop) * target_factor
    stop = rolling_high
    return stop, entry - abs(entry - stop) * target_factor


class DualMovingAverageLineCaptureConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ Bollinger breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 20
    bb_multiplier: PositiveFloat = 0.38
    ema_period: PositiveInt = 80
    highest_high_period: PositiveInt = 7
    lowest_low_period: PositiveInt = 7
    target_factor: PositiveFloat = 1.6
    ema_trend: bool = True
    crossover_check: bool = False
    crossunder_check: bool = False
    inside_bar_pattern_check: bool = True
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DualMovingAverageLineCapture(Strategy):
    """Preserve the completed-bar trading behavior of FMZ strategy 435248.

    Strategy Refactor V3 (2026-09-25): the bracket entry is sized by the shared
    managed capital fraction with the Runtime exposure snapshot instead of the
    legacy fixed 1-unit quantity. The bracket's reduce-only rolling-extreme stop
    and target are kept. An opposite signal cancels the bracket legs and closes
    reduce-only first; the new bracket opens in ``on_position_closed`` only once
    flat with no pending orders.

    Restart protection (2026-09-26): the rolling-extreme stop has no preset distance
    from the fill, so every live bar a net position without an open (or in-flight)
    reduce-only stop, or without a strategy position record, is closed through a
    reduce-only exit latch that blocks entries until flat with nothing pending.
    """

    def __init__(self, config: DualMovingAverageLineCaptureConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        history_size = max(
            config.bb_period,
            config.highest_high_period,
            config.lowest_low_period,
        )
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.closes: deque[float] = deque(maxlen=history_size)
        self.highs: deque[float] = deque(maxlen=history_size)
        self.lows: deque[float] = deque(maxlen=history_size)
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.pending_reversal: tuple[OrderSide, float, float, float] | None = None
        self._exit_pending = False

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
            bands = self._update_indicators(data)
            if bands is not None:
                self.previous_close = data.close.as_double()
                self.previous_upper = bands[1]
                self.previous_lower = bands[2]

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        bands = self._update_indicators(bar)
        if self._restart_guard():
            return
        if bands is None or not self.ema.initialized:
            return
        _, upper, lower = bands
        close = bar.close.as_double()
        open_price = bar.open.as_double()

        long_cross = (
            open_price < upper and close > upper
            if self.config.crossover_check
            else self.previous_close is not None
            and self.previous_upper is not None
            and crossed_above(self.previous_close, self.previous_upper, close, upper)
        )
        short_cross = (
            close < lower and open_price > lower
            if self.config.crossunder_check
            else self.previous_close is not None
            and self.previous_lower is not None
            and crossed_below(self.previous_close, self.previous_lower, close, lower)
        )
        long_signal = long_cross and (not self.config.ema_trend or close > self.ema.value)
        short_signal = short_cross and (not self.config.ema_trend or close < self.ema.value)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and is_short:
            self._begin_reversal(OrderSide.BUY, close)
        elif short_signal and is_long:
            self._begin_reversal(OrderSide.SELL, close)
        elif not self._has_pending_orders():
            if long_signal and not is_long:
                self._submit_bracket(OrderSide.BUY, close)
            elif short_signal and not is_short:
                self._submit_bracket(OrderSide.SELL, close)

        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower

    def _update_indicators(self, bar: Bar) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self.closes.append(close)
        self.highs.append(bar.high.as_double())
        self.lows.append(bar.low.as_double())
        self.ema.update_raw(close)
        if len(self.closes) < self.config.bb_period:
            return None
        return bollinger_bands(
            list(self.closes)[-self.config.bb_period :],
            self.config.bb_multiplier,
        )

    def _restart_guard(self) -> bool:
        """Latch-close a position whose stop was lost across a restart; True while active.

        Orders pending acceptance count as present, so an in-flight stop is never mistaken
        for a missing one.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        if len(positions) == 1 and positions[0].is_long == is_long:
            if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
                return False
            if any(
                order.is_reduce_only and order.order_type in _STOP_ORDER_TYPES
                for order in self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            ):
                return False
        return self._latch_exit()

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.pending_reversal = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_bracket(self, side: OrderSide, signal_close: float) -> None:
        """Submit the source market entry with attached stop and target orders."""
        rolling_high = max(list(self.highs)[-self.config.highest_high_period :])
        rolling_low = min(list(self.lows)[-self.config.lowest_low_period :])
        stop, target = bracket_prices(
            side,
            signal_close,
            rolling_high,
            rolling_low,
            self.config.target_factor,
        )
        self._submit_bracket_prices(side, stop, target, signal_close)

    def _submit_bracket_prices(
        self,
        side: OrderSide,
        stop: float,
        target: float,
        signal_close: float,
    ) -> None:
        """Submit a managed-size bracket using prices frozen on the completed signal bar."""
        assert self.instrument is not None
        quantity = self._quantity(signal_close)
        if quantity is None:
            return
        try:
            stop_price = self.instrument.make_price(stop)
            target_price = self.instrument.make_price(target)
        except ValueError as exc:
            self.log.warning(f"Unable to create bracket order: {exc}")
            return

        orders = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=stop_price,
            tp_price=target_price,
            tp_post_only=False,
        )

    def _begin_reversal(self, side: OrderSide, signal_close: float) -> None:
        """Close the current unit position before opening the opposite bracket."""
        if self.pending_reversal is not None:
            return
        rolling_high = max(list(self.highs)[-self.config.highest_high_period :])
        rolling_low = min(list(self.lows)[-self.config.lowest_low_period :])
        stop, target = bracket_prices(
            side,
            signal_close,
            rolling_high,
            rolling_low,
            self.config.target_factor,
        )
        self.pending_reversal = (side, stop, target, signal_close)
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once flat with no pending orders."""
        if self.pending_reversal is None:
            return
        side, stop, target, signal_close = self.pending_reversal
        self.pending_reversal = None
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending_orders()
        ):
            return
        self._submit_bracket_prices(side, stop, target, signal_close)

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
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.previous_close = None
        self.previous_upper = None
        self.previous_lower = None
        self.pending_reversal = None
        self._exit_pending = False
