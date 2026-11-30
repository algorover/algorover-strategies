from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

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


STRATEGY_SLUG = "dynamic-channel-breakout"


class DynamicChannelBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_period: PositiveInt = 20
    atr_length: PositiveInt = 20
    stop_lookback: PositiveInt = 3
    stop_atr_divisor: PositiveFloat = 3.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00081


class ChannelSignal(NamedTuple):
    """Signal result for one completed bar.

    The tuple contains upward and downward center crosses followed by the
    long and short ATR-stop conditions.
    """

    cross_up: bool
    cross_down: bool
    long_stop: bool
    short_stop: bool


class DynamicChannelBreakout(Strategy):
    """Trade both directions on prior-close channel-center crossings.

    The channel, three-bar stop anchors, and ATR value exclude the current
    bar, matching the explicit PineScript history references. ATR uses
    Wilder's recursive moving average after its initial simple average.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. A center cross against the open position closes it
    reduce-only first and opens the new side only in ``on_position_closed`` once the
    account is flat with no pending orders (previously the close and the new entry were
    submitted together). The source ATR stop exit latches (cancel open orders, keep
    closing reduce-only) until flat with nothing pending and never reverses.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed trade_size mapped
    to order_fraction), close-then-open reversal and exit latch.
    """

    def __init__(self, config: DynamicChannelBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.channel_period))
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._true_ranges: deque[float] = deque(maxlen=int(config.atr_length))
        self._atr_value: float | None = None
        self._previous_close: float | None = None
        self._previous_center: float | None = None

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
            self._advance_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance_bar(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if signal is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = (is_long and signal.long_stop) or (is_short and signal.short_stop)
        if self._exit_pending or stop_hit:
            # An ATR stop only exits; it never reverses on the same path.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        close = bar.close.as_double()
        if is_long and signal.cross_down:
            self._reverse(OrderSide.SELL, close)
        elif is_short and signal.cross_up:
            self._reverse(OrderSide.BUY, close)
        elif not is_long and not is_short:
            if signal.cross_up:
                self._enter(OrderSide.BUY, close)
            elif signal.cross_down:
                self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _advance_bar(self, bar: Bar) -> ChannelSignal | None:
        return self._advance_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _advance_values(self, *, high: float, low: float, close: float) -> ChannelSignal | None:
        """Advance indicator state and return signals based on prior bars."""
        center = self._channel_center()
        ready = (
            center is not None
            and self._previous_center is not None
            and self._previous_close is not None
            and self._atr_value is not None
            and len(self._lows) == int(self.config.stop_lookback)
            and len(self._highs) == int(self.config.stop_lookback)
        )

        signal: ChannelSignal | None = None
        if ready:
            cross_up = close > center and self._previous_close <= self._previous_center
            cross_down = close < center and self._previous_close >= self._previous_center
            long_stop_price = min(self._lows) - self._atr_value / float(
                self.config.stop_atr_divisor,
            )
            short_stop_price = max(self._highs) + self._atr_value / float(
                self.config.stop_atr_divisor,
            )
            signal = ChannelSignal(
                cross_up=cross_up,
                cross_down=cross_down,
                long_stop=close < long_stop_price,
                short_stop=close > short_stop_price,
            )

        self._update_atr(high=high, low=low, close=close)
        self._closes.append(close)
        self._lows.append(low)
        self._highs.append(high)
        self._previous_close = close
        self._previous_center = center
        return signal

    def _channel_center(self) -> float | None:
        if len(self._closes) < int(self.config.channel_period):
            return None
        return (max(self._closes) + min(self._closes)) / 2.0

    def _update_atr(self, *, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        length = int(self.config.atr_length)
        if self._atr_value is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == length:
                self._atr_value = sum(self._true_ranges) / float(length)
            return
        self._atr_value = ((self._atr_value * (length - 1)) + true_range) / float(length)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lows.clear()
        self._highs.clear()
        self._true_ranges.clear()
        self._atr_value = None
        self._previous_close = None
        self._previous_center = None
        self._exit_pending = False
        self._deferred_entry = None
