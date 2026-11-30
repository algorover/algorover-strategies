from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


_HOUR_NS = 60 * 60 * 1_000_000_000


class _WilderAtr:
    """Calculate TradingView-compatible Wilder ATR values from completed bars."""

    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + true_range) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._seed.clear()


def _entry_direction(
    open_price: float,
    close_price: float,
    bar_open_hour: int,
    start_hour: int,
    activate_long: bool,
    activate_short: bool,
) -> int:
    """Return 1 for long, -1 for short, or 0 for no source entry signal."""
    if bar_open_hour < start_hour:
        return 0
    if activate_long and close_price > open_price:
        return 1
    if activate_short and close_price < open_price:
        return -1
    return 0


def _pine_exit_prices(
    entry_price: float,
    close_price: float,
    atr_value: float,
    take_profit_ratio: float,
    price_increment: float,
    is_long: bool,
) -> tuple[float, float]:
    """Convert the Pine ``loss`` and ``profit`` tick distances into prices.

    The FMZ source passes price-like expressions to Pine's distance parameters.
    Preserving those expressions as tick distances is essential because treating
    them as absolute stop and limit prices would materially change the strategy.
    """
    loss_distance = (close_price - atr_value) * price_increment
    profit_distance = (close_price + take_profit_ratio * atr_value) * price_increment
    if is_long:
        return entry_price - loss_distance, entry_price + profit_distance
    return entry_price + loss_distance, entry_price - profit_distance


class CandlestickDirectionTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    start_hour: int = 9
    activate_long: bool = True
    activate_short: bool = True
    take_profit_ratio: PositiveFloat = 1.5
    atr_length: PositiveInt = 14
    notional_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1


class CandlestickDirectionTrendFollowing(Strategy):
    """Follow one-hour candle direction with the source ATR exit distances.

    This ports FMZ strategy 442076. Bullish candles enter or maintain a long
    position and bearish candles enter or maintain a short position after the
    configured UTC opening hour. Pine's default no-pyramiding behavior is kept,
    while an opposite signal reverses the net position.
    """

    def __init__(self, config: CandlestickDirectionTrendFollowingConfig) -> None:
        super().__init__(config)
        if not 0 <= config.start_hour <= 23:
            raise ValueError("start_hour must be between 0 and 23")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = _WilderAtr(int(config.atr_length))
        self._entry_price = 0.0
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._position_is_long = False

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
            self._update_atr(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and self._exit_hit(high, low, is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_state()
            is_long = False
            is_short = False

        atr_value = self._update_atr(bar)
        if self._has_pending():
            return

        direction = _entry_direction(
            bar.open.as_double(),
            close,
            self._bar_open_hour(bar.ts_event),
            self.config.start_hour,
            self.config.activate_long,
            self.config.activate_short,
        )
        entered = False
        if direction == 1 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            entered = self._enter(OrderSide.BUY, close)
            if entered:
                self._entry_price = close
                self._position_is_long = True
        elif direction == -1 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            entered = self._enter(OrderSide.SELL, close)
            if entered:
                self._entry_price = close
                self._position_is_long = False

        if (is_long or is_short or entered) and atr_value is not None:
            self._update_exit_prices(close, atr_value)

    @staticmethod
    def _bar_open_hour(ts_event: int) -> int:
        """Return the UTC opening hour for a one-hour bar timestamped at close."""
        return int(((ts_event - _HOUR_NS) // _HOUR_NS) % 24)

    def _update_atr(self, bar: Bar) -> float | None:
        return self._atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _update_exit_prices(self, close: float, atr_value: float) -> None:
        assert self.instrument is not None
        entry_price = self._entry_price or close
        self._stop_price, self._take_profit_price = _pine_exit_prices(
            entry_price,
            close,
            atr_value,
            float(self.config.take_profit_ratio),
            self.instrument.price_increment.as_double(),
            self._position_is_long,
        )

    def _exit_hit(self, high: float, low: float, is_long: bool) -> bool:
        if self._stop_price is None or self._take_profit_price is None:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_exit_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = None
        self._take_profit_price = None

    def _has_pending(self) -> bool:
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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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
                strategy_slug="candlestick-direction-trend-following", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candlestick-direction-trend-following", instrument_id=str(self.config.instrument_id),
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
        self._atr.reset()
        self._clear_exit_state()
        self._position_is_long = False

        return True
