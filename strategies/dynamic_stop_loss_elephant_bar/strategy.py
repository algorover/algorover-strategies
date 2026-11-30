from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-stop-loss-elephant-bar"


@dataclass(frozen=True)
class ElephantBarSignal:
    """Return structure for the source long and short entry signals."""

    buy: bool
    sell: bool


@dataclass(frozen=True)
class ExitPrices:
    """Return structure for the source entry-time protective prices."""

    stop_loss: float
    take_profit: float


def elephant_bar_signal(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    body_sizes: tuple[float, ...],
    num_bars: int,
    valid_close_percent: float,
    size_multiplier: float,
) -> ElephantBarSignal:
    """Return Pine-compatible signals using an SMA that includes this bar."""
    if len(body_sizes) < num_bars:
        return ElephantBarSignal(buy=False, sell=False)

    recent_sizes = body_sizes[-num_bars:]
    average_size = sum(recent_sizes) / num_bars
    body_size = abs(close - open_price)
    upper_shadow = high - max(close, open_price)
    lower_shadow = min(close, open_price) - low
    bar_range = high - low

    upper_shadow_large = upper_shadow >= 2.0 * body_size
    lower_shadow_large = lower_shadow >= 2.0 * body_size
    close_near_high = close >= high - bar_range * 0.1
    close_near_low = close <= low + bar_range * 0.1
    hammer = (
        upper_shadow_large
        and close_near_high
        and abs(high - low) > 1.5 * average_size
    )
    inverted_hammer = (
        lower_shadow_large
        and close_near_low
        and abs(low - high) > 1.5 * average_size
    )
    close_distance = valid_close_percent / 100.0 * bar_range
    valid_close = close >= high - close_distance or close <= low + close_distance
    large_body = body_size > size_multiplier * average_size
    size_condition = large_body and (valid_close or hammer or inverted_hammer)
    return ElephantBarSignal(
        buy=size_condition and close > open_price,
        sell=size_condition and close < open_price,
    )


def entry_exit_prices(
    *,
    is_long: bool,
    previous_high: float,
    previous_low: float,
    close: float,
    body_size: float,
    profit_multiplier: float,
) -> ExitPrices:
    """Return the stop and target submitted by the Pine entry branch."""
    if is_long:
        return ExitPrices(
            stop_loss=previous_low + body_size / 5.0,
            take_profit=close + profit_multiplier * body_size,
        )
    return ExitPrices(
        stop_loss=previous_high - body_size / 5.0,
        take_profit=close - profit_multiplier * body_size,
    )


class DynamicStopLossElephantBarConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 478740."""

    instrument_id: InstrumentId
    bar_type: BarType
    num_bars: PositiveInt = 15
    valid_close_percent: PositiveFloat = 10.0
    size_multiplier: PositiveFloat = 1.8
    profit_multiplier: PositiveFloat = 1.8
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.223221
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicStopLossElephantBar(Strategy):
    """Trade large directional candle bodies with bracket protection.

    The bracket entry goes only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (the former hard-coded one-unit size maps to
    ``order_fraction``); the resting stop-market child remains the loss exit. A position
    left without any working protective order is closed: the exit latches (cancel open
    orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and unprotected-position
    exit latch.
    """

    def __init__(self, config: DynamicStopLossElephantBarConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._body_sizes: deque[float] = deque(maxlen=int(config.num_bars))
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_high = self._previous_high
        previous_low = self._previous_low
        signal = self._update_signal(bar)
        in_position = bool(self.cache.positions_open(instrument_id=self.config.instrument_id))
        if self._exit_pending or (in_position and not self._has_pending_orders()):
            # A position without its bracket children is closed rather than held unprotected.
            if self._latch_exit(in_position):
                return
            in_position = False
        if previous_high is None or previous_low is None:
            return
        if in_position:
            return
        if self._has_pending_orders():
            return

        if signal.buy:
            self._enter_with_protection(
                side=OrderSide.BUY,
                bar=bar,
                previous_high=previous_high,
                previous_low=previous_low,
            )
        elif signal.sell:
            self._enter_with_protection(
                side=OrderSide.SELL,
                bar=bar,
                previous_high=previous_high,
                previous_low=previous_low,
            )

    def _update_signal(self, bar: Bar) -> ElephantBarSignal:
        """Update rolling bar state and return the current signal pair."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._body_sizes.append(abs(close - open_price))
        signal = elephant_bar_signal(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            body_sizes=tuple(self._body_sizes),
            num_bars=int(self.config.num_bars),
            valid_close_percent=float(self.config.valid_close_percent),
            size_multiplier=float(self.config.size_multiplier),
        )
        self._previous_high = high
        self._previous_low = low
        return signal

    def _enter_with_protection(
        self,
        *,
        side: OrderSide,
        bar: Bar,
        previous_high: float,
        previous_low: float,
    ) -> None:
        """Submit the one-unit market entry and its linked protective orders."""
        assert self.instrument is not None
        close = bar.close.as_double()
        prices = entry_exit_prices(
            is_long=side == OrderSide.BUY,
            previous_high=previous_high,
            previous_low=previous_low,
            close=close,
            body_size=abs(close - bar.open.as_double()),
            profit_multiplier=float(self.config.profit_multiplier),
        )
        try:
            stop_price = self.instrument.make_price(prices.stop_loss)
            take_profit_price = self.instrument.make_price(prices.take_profit)
        except ValueError:
            return
        quantity = self._quantity(close)
        if quantity is None:
            return
        try:
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                sl_trigger_price=stop_price,
                tp_price=take_profit_price,
                tp_post_only=False,
            )
        except ValueError:
            return
        # The Pine source submits strategy.exit only in the entry branch, so the
        # later series assignments do not replace these initial protective orders.

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy already has an active entry or exit."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._body_sizes.clear()
        self._previous_high = None
        self._previous_low = None
        self._exit_pending = False
