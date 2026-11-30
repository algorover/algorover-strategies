from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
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


def signal_direction(
    previous_ema1: float,
    previous_ema2: float,
    ema1: float,
    ema2: float,
    ema3: float,
    rsi: float,
    rsi_threshold: float,
    macd_histogram: float,
    hlcc4: float,
    open_price: float,
    close_price: float,
) -> OrderSide | None:
    """Return the original PineScript entry direction for a completed bar."""
    crossed_up = previous_ema1 <= previous_ema2 and ema1 > ema2
    if (
        crossed_up
        and hlcc4 > ema3
        and rsi > rsi_threshold
        and close_price > open_price
        and macd_histogram > 0.0
    ):
        return OrderSide.BUY

    crossed_down = previous_ema1 >= previous_ema2 and ema1 < ema2
    if (
        crossed_down
        and hlcc4 < ema3
        and rsi < rsi_threshold
        and close_price < open_price
        and macd_histogram < 0.0
    ):
        return OrderSide.SELL
    return None


def protective_prices(
    close_price: float,
    side: OrderSide,
    take_profit_ticks: int,
    stop_loss_ticks: int,
    tick_size: float,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices based on the signal close."""
    take_profit_offset = take_profit_ticks * tick_size
    stop_loss_offset = stop_loss_ticks * tick_size
    if side == OrderSide.BUY:
        return close_price + take_profit_offset, close_price - stop_loss_offset
    return close_price - take_profit_offset, close_price + stop_loss_offset


class _WilderRsi:
    """Calculate RSI with Wilder smoothing, matching PineScript ta.rsi."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_value: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> None:
        if self.previous_value is None:
            self.previous_value = value
            return
        change = value - self.previous_value
        self.previous_value = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
            self.initialized = True
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 0.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_value = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.initialized = False


class _Macd:
    """Calculate the MACD histogram from three exponential averages."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self.histogram = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)
        self.histogram = self.line - self.signal.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self.histogram = 0.0


STRATEGY_SLUG = "ema-rsi-macd-dynamic-tp-sl"


class EmaRsiMacdDynamicTpSlStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily EMA, RSI, and MACD crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema1_length: PositiveInt = 9
    ema2_length: PositiveInt = 21
    ema3_length: PositiveInt = 34
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_smoothing: PositiveInt = 9
    take_profit_ticks: PositiveInt = 10
    stop_loss_ticks: PositiveInt = 10
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00007513
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00009016
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class EmaRsiMacdDynamicTpSlStrategy(Strategy):
    """Faithful bar-based migration of FMZ strategy 454147.

    Opening orders are market brackets (entry plus reduce-only tick take-profit and stop
    orders from the signal close) sized only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot; the legacy fixed 1-unit quantity maps to
    ``order_fraction`` at the benchmark-window median price. An opposite signal cancels the
    bracket and closes reduce-only without opening on that bar. A net position without a
    working protective stop (restart/external) is closed reduce-only and latched (cancel open
    orders, keep closing) until actually flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and unprotected-position latch.
    """

    def __init__(self, config: EmaRsiMacdDynamicTpSlStrategyConfig) -> None:
        super().__init__(config)
        if config.ema1_length >= config.ema2_length:
            raise ValueError("EMA 1 length must be less than EMA 2 length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than MACD slow length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.ema1 = ExponentialMovingAverage(config.ema1_length)
        self.ema2 = ExponentialMovingAverage(config.ema2_length)
        self.ema3 = ExponentialMovingAverage(config.ema3_length)
        self.rsi = _WilderRsi(config.rsi_length)
        self.macd = _Macd(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_smoothing,
        )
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous_ema1 = self.ema1.value
        previous_ema2 = self.ema2.value
        hlcc4 = self._update_indicators(bar)
        in_position = self._has_position()
        if self._exit_pending or (in_position and not self._has_protective_stop()):
            if self._latch_exit(in_position):
                return
            in_position = False
        if not self._ready():
            return

        side = signal_direction(
            previous_ema1,
            previous_ema2,
            self.ema1.value,
            self.ema2.value,
            self.ema3.value,
            self.rsi.value,
            self.config.rsi_threshold,
            self.macd.histogram,
            hlcc4,
            bar.open.as_double(),
            bar.close.as_double(),
        )
        if side is None:
            return
        if self._position_is_opposite(side):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not in_position and not self._has_pending_orders():
            self._submit_entry(side, bar.close.as_double())

    def _has_protective_stop(self) -> bool:
        """True while a stop-market order of this strategy is working or in flight."""
        orders = [
            *self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ]
        return any(order.order_type == OrderType.STOP_MARKET for order in orders)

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

    def _update_indicators(self, bar: Bar) -> float:
        hlcc4 = (
            bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double() * 2.0
        ) / 4.0
        self.ema1.update_raw(hlcc4)
        self.ema2.update_raw(hlcc4)
        self.ema3.update_raw(hlcc4)
        self.rsi.update_raw(hlcc4)
        self.macd.update_raw(hlcc4)
        return hlcc4

    def _ready(self) -> bool:
        return (
            self.ema1.initialized
            and self.ema2.initialized
            and self.ema3.initialized
            and self.rsi.initialized
            and self.macd.initialized
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(
            self.config.instrument_id
        ) or self.portfolio.is_net_short(self.config.instrument_id)

    def _position_is_opposite(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_short(self.config.instrument_id)
        return self.portfolio.is_net_long(self.config.instrument_id)

    def _submit_entry(self, side: OrderSide, signal_close: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(signal_close)
        if quantity is None:
            return

        tick_size = self.instrument.price_increment.as_double()
        take_profit, stop_loss = protective_prices(
            signal_close,
            side,
            self.config.take_profit_ticks,
            self.config.stop_loss_ticks,
            tick_size,
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema1.reset()
        self.ema2.reset()
        self.ema3.reset()
        self.rsi.reset()
        self.macd.reset()
        self._exit_pending = False
