from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "donchian-sma200-mid-stop"


class DonchianSma200MidStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    sma_length: PositiveInt = 200
    mid_stop_fraction: PositiveFloat = 0.45
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianSma200MidStop(Strategy):
    """Donchian upper/lower expansion with SMA200 filter and mid-channel stops.

    FMZ index 3194 (Trend-Breakout-Trading-Strategy-Based-on-Donchian-Channel-and-Moving-Average.md).
    Long when Donchian upper makes a new length-bar high and close is above SMA200; short when
    lower makes a new length-bar low and close is below SMA200. ``strategy.exit`` stop prices
    refresh each bar at 45% from mid toward the opposite rail. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the old side is live. The existing
    mid-channel stop is the loss exit: a completed bar breaching it cancels open orders
    and closes reduce-only through a latch that holds (no entries) until actually flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    mid-stop exit latch.
    """

    def __init__(self, config: DonchianSma200MidStopConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.mid_stop_fraction > 1.0:
            raise ValueError("mid_stop_fraction must be <= 1")
        lb = int(config.channel_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._upper_history: deque[float] = deque(maxlen=lb)
        self._lower_history: deque[float] = deque(maxlen=lb)
        self._sma = SimpleMovingAverage(config.sma_length)
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            levels = self._levels(data)
            if levels is not None:
                self._upper_history.append(levels[0])
                self._lower_history.append(levels[1])

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        levels = self._levels(bar)
        if levels is None:
            return
        upper, lower, mid = levels
        close = bar.close.as_double()
        long_sig, short_sig = self._signals(upper, lower, close)
        self._upper_history.append(upper)
        self._lower_history.append(lower)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = self._stop_price > 0.0 and (
            (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price)
        )
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        frac = float(self.config.mid_stop_fraction)
        long_stop = mid - frac * (mid - lower)
        short_stop = mid + frac * (upper - mid)
        if long_sig:
            side, stop = OrderSide.BUY, long_stop
        elif short_sig:
            side, stop = OrderSide.SELL, short_stop
        else:
            if is_long:
                self._stop_price = long_stop
            elif is_short:
                self._stop_price = short_stop
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            self._stop_price = stop
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._stop_price = stop
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = stop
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

    def _signals(self, upper: float, lower: float, close: float) -> tuple[bool, bool]:
        if not self._sma.initialized or len(self._upper_history) < int(self.config.channel_length):
            return False, False
        prev_upper_max = max(self._upper_history)
        prev_lower_min = min(self._lower_history)
        long_sig = upper > prev_upper_max and close > self._sma.value
        short_sig = lower < prev_lower_min and close < self._sma.value
        return long_sig, short_sig

    def _levels(self, bar: Bar) -> tuple[float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._sma.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        lb = int(self.config.channel_length)
        if len(self._highs) < lb:
            return None
        upper = max(self._highs)
        lower = min(self._lows)
        mid = (upper + lower) / 2.0
        return upper, lower, mid

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._upper_history.clear()
        self._lower_history.clear()
        self._sma.reset()
        self._stop_price = 0.0
