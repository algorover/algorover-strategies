from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "three-line-strike-adx"


@dataclass(frozen=True)
class Candle:
    """Minimal closed-candle structure used by the pattern helper."""

    open: float
    close: float


@dataclass(frozen=True)
class StrikeSignal:
    """Return structure for the bullish and bearish source signals."""

    bullish: bool
    bearish: bool


@dataclass(frozen=True)
class ExitPrices:
    """Return structure for fixed stop-loss and take-profit prices."""

    stop_loss: float
    take_profit: float


class WilderRma:
    """Pine-compatible Wilder moving average with an SMA seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float | None) -> float | None:
        """Update the average, skipping undefined values as Pine does."""
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceAdx:
    """Reproduce the source script's exact manually calculated ADX series."""

    def __init__(self, period: int) -> None:
        self.plus_dm = WilderRma(period)
        self.minus_dm = WilderRma(period)
        self.true_range = WilderRma(period)
        self.adx = WilderRma(period)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.adx.initialized

    @property
    def value(self) -> float | None:
        return self.adx.value

    def update(self, *, high: float, low: float, close: float) -> float | None:
        """Update ADX using the source's nonstandard low-change comparison."""
        if self._previous_close is None:
            true_range = high - low
            high_change = None
            low_change = None
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            high_change = high - self._previous_high  # type: ignore[operator]
            low_change = low - self._previous_low  # type: ignore[operator]

        plus_dm = (
            high_change
            if high_change is not None
            and low_change is not None
            and high_change > low_change
            and high_change > 0.0
            else 0.0
        )
        minus_dm = (
            low_change
            if high_change is not None
            and low_change is not None
            and low_change > high_change
            and low_change > 0.0
            else 0.0
        )
        smoothed_plus = self.plus_dm.update(plus_dm)
        smoothed_minus = self.minus_dm.update(minus_dm)
        smoothed_tr = self.true_range.update(true_range)

        dx = None
        if smoothed_plus is not None and smoothed_minus is not None and smoothed_tr:
            plus_di = smoothed_plus / smoothed_tr * 100.0
            minus_di = smoothed_minus / smoothed_tr * 100.0
            denominator = plus_di + minus_di
            if denominator != 0.0:
                dx = abs(plus_di - minus_di) / denominator * 100.0

        self._previous_high = high
        self._previous_low = low
        self._previous_close = close
        return self.adx.update(dx)

    def reset(self) -> None:
        self.plus_dm.reset()
        self.minus_dm.reset()
        self.true_range.reset()
        self.adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None


def three_line_strike_signal(
    candles: list[Candle],
    *,
    adx: float | None,
    adx_threshold: float,
    enable_bullish: bool = True,
    enable_bearish: bool = True,
) -> StrikeSignal:
    """Return source-compatible signals for four consecutive closed candles."""
    if len(candles) != 4 or adx is None or adx <= adx_threshold:
        return StrikeSignal(bullish=False, bearish=False)

    first, second, previous, current = candles
    previous_body = previous.close - previous.open
    current_body = current.close - current.open
    current_is_larger = abs(current_body) > abs(previous_body)

    three_red = all(candle.close < candle.open for candle in (first, second, previous))
    three_green = all(candle.close > candle.open for candle in (first, second, previous))
    bullish_engulfing = current.close > current.open and previous.close < previous.open
    bearish_engulfing = current.close < current.open and previous.close > previous.open
    return StrikeSignal(
        bullish=enable_bullish and three_red and current_is_larger and bullish_engulfing,
        bearish=enable_bearish and three_green and current_is_larger and bearish_engulfing,
    )


def exit_prices(
    *,
    is_long: bool,
    close: float,
    atr: float,
    stop_loss_atr: float,
    take_profit_atr: float,
) -> ExitPrices:
    """Return the entry bar's source-compatible ATR exit prices."""
    if is_long:
        return ExitPrices(
            stop_loss=close - stop_loss_atr * atr,
            take_profit=close + take_profit_atr * atr,
        )
    return ExitPrices(
        stop_loss=close + stop_loss_atr * atr,
        take_profit=close - take_profit_atr * atr,
    )


class ThreeLineStrikeAdxConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 482921."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    adx_period: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stop_loss_atr: PositiveFloat = 1.0
    take_profit_atr: PositiveFloat = 2.0
    enable_bullish: bool = True
    enable_bearish: bool = True
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class ThreeLineStrikeAdx(Strategy):
    """Trade hourly three-line strikes filtered by the source ADX calculation."""

    def __init__(self, config: ThreeLineStrikeAdxConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_atr < 0.01 or config.take_profit_atr < 0.01:
            raise ValueError("ATR exit multiples must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self.adx = SourceAdx(config.adx_period)
        self._candles: deque[Candle] = deque(maxlen=4)
        self._stop_order = None
        self._take_profit_order = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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

        signal = self._update_signal(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if self._exit_pending and self._latch_exit(bool(positions)):
            return
        if positions and not self._has_stop_order():
            # Position without a working reduce-only stop (e.g. after restart): close it.
            self._latch_exit(True)
            return
        if not self.atr.initialized or not self.adx.initialized:
            return

        close = bar.close.as_double()
        if not positions:
            if self._has_pending_orders():
                return
            self._clear_protective_orders()
            if signal.bullish:
                self._enter_with_protection(OrderSide.BUY, close, self.atr.value)
            elif signal.bearish:
                self._enter_with_protection(OrderSide.SELL, close, self.atr.value)
            return

        position = positions[0]
        opposite_signal = (position.is_long and signal.bearish) or (
            position.is_short and signal.bullish
        )
        if opposite_signal:
            side = OrderSide.SELL if position.is_long else OrderSide.BUY
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_protective_orders()
            # Open the opposite side only after the close fills and no opening order is pending.
            self._deferred_entry = (side, close, self.atr.value)
            return

        same_signal = (position.is_long and signal.bullish) or (
            position.is_short and signal.bearish
        )
        if same_signal:
            self._refresh_protective_orders(is_long=position.is_long, bar=bar)

    def _update_signal(self, bar: Bar) -> StrikeSignal:
        """Update indicators and candle history, then return the current signal."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        adx = self.adx.update(high=high, low=low, close=close)
        self._candles.append(Candle(open=open_price, close=close))
        return three_line_strike_signal(
            list(self._candles),
            adx=adx,
            adx_threshold=float(self.config.adx_threshold),
            enable_bullish=self.config.enable_bullish,
            enable_bearish=self.config.enable_bearish,
        )

    def _enter_with_protection(self, side: OrderSide, close: float, atr: float) -> None:
        """Submit a sized market entry with linked reduce-only ATR stop-loss and take-profit children."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        prices = exit_prices(
            is_long=side == OrderSide.BUY,
            close=close,
            atr=atr,
            stop_loss_atr=float(self.config.stop_loss_atr),
            take_profit_atr=float(self.config.take_profit_atr),
        )
        try:
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                sl_trigger_price=self.instrument.make_price(prices.stop_loss),
                tp_price=self.instrument.make_price(prices.take_profit),
                tp_post_only=False,
            )
        except ValueError:
            return
        # Nautilus bracket lists contain entry, stop-loss, then take-profit (both reduce-only).
        self._stop_order = order_list.orders[1]
        self._take_profit_order = order_list.orders[2]

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_protective_orders()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_opening_order():
            return
        self._enter_with_protection(*entry)

    def _orders(self) -> list:
        return list(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        ) + list(
            self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._orders())

    def _has_opening_order(self) -> bool:
        """Non-reduce-only working orders; bracket children still being cancelled do not count."""
        return any(not order.is_reduce_only for order in self._orders())

    def _has_stop_order(self) -> bool:
        return any(
            order.order_type == OrderType.STOP_MARKET and order.is_reduce_only for order in self._orders()
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _refresh_protective_orders(self, *, is_long: bool, bar: Bar) -> None:
        """Match strategy.exit updates when another same-side signal appears."""
        if self._stop_order is None or self._take_profit_order is None:
            return
        prices = exit_prices(
            is_long=is_long,
            close=bar.close.as_double(),
            atr=self.atr.value,
            stop_loss_atr=float(self.config.stop_loss_atr),
            take_profit_atr=float(self.config.take_profit_atr),
        )
        assert self.instrument is not None
        stop_price = self.instrument.make_price(prices.stop_loss)
        take_profit_price = self.instrument.make_price(prices.take_profit)
        if self._stop_order.trigger_price != stop_price:
            self.modify_order(self._stop_order, trigger_price=stop_price)
        if self._take_profit_order.price != take_profit_price:
            self.modify_order(self._take_profit_order, price=take_profit_price)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_protective_orders(self) -> None:
        self._stop_order = None
        self._take_profit_order = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self.adx.reset()
        self._candles.clear()
        self._clear_protective_orders()
