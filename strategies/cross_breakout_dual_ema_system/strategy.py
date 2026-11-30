from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CrossBreakoutDualEmaSystemConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 32
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.1
    warmup_days: PositiveInt = 2


@dataclass(frozen=True)
class _Signals:
    """Signal transitions produced after one completed bar."""

    enter_long: bool = False
    enter_short: bool = False
    exit_long: bool = False
    exit_short: bool = False


class CrossBreakoutDualEmaSystem(Strategy):
    """Trade confirmed breakouts around high-price and low-price EMAs.

    The FMZ source uses hourly bars and EMA(32). After a close crosses an EMA,
    a fully detached candle establishes a mutable breakout level. A breakout
    bar arms the entry, and the following same-colored bar enters. Longs exit
    below the low EMA and shorts exit above the high EMA.
    """

    def __init__(self, config: CrossBreakoutDualEmaSystemConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed the measured exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_high = ExponentialMovingAverage(int(config.ema_period))
        self._ema_low = ExponentialMovingAverage(int(config.ema_period))
        self._reset_signal_state()

    def _reset_signal_state(self) -> None:
        self._bar_index = -1
        self._previous_close: float | None = None
        self._previous_ema_high: float | None = None
        self._previous_ema_low: float | None = None
        self._last_cross_above_index: int | None = None
        self._last_cross_below_index: int | None = None
        self._last_no_touch_green_index: int | None = None
        self._last_no_touch_red_index: int | None = None
        self._first_green_high: float | None = None
        self._first_red_low: float | None = None
        self._waiting_for_long = False
        self._waiting_for_short = False
        self._in_long_trade = False
        self._in_short_trade = False
        self._previous_long_breakout = False
        self._previous_short_breakout = False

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        if signals.enter_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signals.enter_short:
            self._enter(OrderSide.SELL, bar.close.as_double())

        if signals.exit_long or signals.exit_short:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> _Signals | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_high.update_raw(high)
        self._ema_low.update_raw(low)
        if not (self._ema_high.initialized and self._ema_low.initialized):
            return None

        return self._evaluate_bar(
            open_=bar.open.as_double(),
            high=high,
            low=low,
            close=bar.close.as_double(),
            ema_high=float(self._ema_high.value),
            ema_low=float(self._ema_low.value),
            trade=trade,
        )

    def _evaluate_bar(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        ema_high: float,
        ema_low: float,
        trade: bool = True,
    ) -> _Signals:
        """Advance the Pine-compatible state machine and return bar signals."""

        self._bar_index += 1
        cross_above = (
            self._previous_close is not None
            and self._previous_ema_high is not None
            and close > ema_high
            and self._previous_close <= self._previous_ema_high
        )
        cross_below = (
            self._previous_close is not None
            and self._previous_ema_low is not None
            and close < ema_low
            and self._previous_close >= self._previous_ema_low
        )
        no_touch_green = close > open_ and low > ema_high
        no_touch_red = close < open_ and high < ema_low

        if cross_above:
            self._last_cross_above_index = self._bar_index
        if cross_below:
            self._last_cross_below_index = self._bar_index

        if not trade:
            self._remember_bar(close, ema_high, ema_low, no_touch_green, no_touch_red)
            return _Signals()

        flat = not self._in_long_trade and not self._in_short_trade
        if cross_above and flat:
            self._first_green_high = None
            self._waiting_for_long = True
        if cross_below and flat:
            self._first_red_low = None
            self._waiting_for_short = True

        green_after_cross = (
            no_touch_green
            and self._waiting_for_long
            and self._last_cross_above_index is not None
            and self._last_no_touch_green_index is not None
            and self._last_cross_above_index > self._last_no_touch_green_index
        )
        red_after_cross = (
            no_touch_red
            and self._waiting_for_short
            and self._last_cross_below_index is not None
            and self._last_no_touch_red_index is not None
            and self._last_cross_below_index > self._last_no_touch_red_index
        )
        if green_after_cross:
            self._first_green_high = high
        if red_after_cross:
            self._first_red_low = low

        long_breakout = (
            self._first_green_high is not None
            and high > self._first_green_high
            and self._waiting_for_long
        )
        short_breakout = (
            self._first_red_low is not None
            and low < self._first_red_low
            and self._waiting_for_short
        )
        enter_long = self._previous_long_breakout and close > open_ and flat
        enter_short = self._previous_short_breakout and close < open_ and flat

        if enter_long:
            self._waiting_for_long = False
            self._in_long_trade = True
        if enter_short:
            self._waiting_for_short = False
            self._in_short_trade = True

        exit_long = close < ema_low and self._in_long_trade
        exit_short = close > ema_high and self._in_short_trade
        if exit_long:
            self._in_long_trade = False
        if exit_short:
            self._in_short_trade = False

        self._previous_long_breakout = long_breakout
        self._previous_short_breakout = short_breakout
        self._remember_bar(close, ema_high, ema_low, no_touch_green, no_touch_red)
        return _Signals(enter_long, enter_short, exit_long, exit_short)

    def _remember_bar(
        self,
        close: float,
        ema_high: float,
        ema_low: float,
        no_touch_green: bool,
        no_touch_red: bool,
    ) -> None:
        self._previous_close = close
        self._previous_ema_high = ema_high
        self._previous_ema_low = ema_low
        if no_touch_green:
            self._last_no_touch_green_index = self._bar_index
        if no_touch_red:
            self._last_no_touch_red_index = self._bar_index

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._has_pending():
            return
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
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
                strategy_slug="cross-breakout-dual-ema-system", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cross-breakout-dual-ema-system", instrument_id=str(self.config.instrument_id),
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
        self._ema_high.reset()
        self._ema_low.reset()
        self._reset_signal_state()
