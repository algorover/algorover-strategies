from __future__ import annotations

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


STRATEGY_SLUG = "three-line-strike-atr-ema"


@dataclass(frozen=True)
class ThreeLineStrikeSignal:
    """Return structure for the bearish and bullish source signals."""

    bearish: bool
    bullish: bool


@dataclass(frozen=True)
class ExitPrices:
    """Return structure for fixed stop-loss and take-profit prices."""

    stop_loss: float
    take_profit: float


def next_ema(*, previous: float | None, close: float, period: int) -> float:
    """Return the next Pine-compatible exponentially weighted close."""
    if previous is None:
        return close
    alpha = 2.0 / (period + 1.0)
    return alpha * close + (1.0 - alpha) * previous


def three_line_strike_signal(
    *,
    current_open: float,
    current_close: float,
    prior_candles: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    ema: float,
    show_bearish: bool = True,
    show_bullish: bool = True,
) -> ThreeLineStrikeSignal:
    """Return source signals from three prior candles and the current closed bar."""
    candle_one, candle_two, candle_three = prior_candles
    prior_bodies = tuple(close - open_price for open_price, close in prior_candles)
    current_body = current_close - current_open
    larger_than_previous = abs(current_body) > abs(candle_one[1] - candle_one[0])

    bearish_pattern = (
        all(body > 0.0 for body in prior_bodies)
        and current_body < 0.0
        and larger_than_previous
    )
    bullish_pattern = (
        all(body < 0.0 for body in prior_bodies)
        and current_body > 0.0
        and larger_than_previous
    )
    return ThreeLineStrikeSignal(
        bearish=show_bearish and bearish_pattern and current_close < ema,
        bullish=show_bullish and bullish_pattern and current_close > ema,
    )


def exit_prices(
    *,
    is_long: bool,
    close: float,
    atr: float,
    stop_loss_atr: float,
    take_profit_atr: float,
) -> ExitPrices:
    """Return the source strategy's entry-bar ATR protection prices."""
    if is_long:
        return ExitPrices(
            stop_loss=close - stop_loss_atr * atr,
            take_profit=close + take_profit_atr * atr,
        )
    return ExitPrices(
        stop_loss=close + stop_loss_atr * atr,
        take_profit=close - take_profit_atr * atr,
    )


class ThreeLineStrikeAtrEmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 482466."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    ema_period: PositiveInt = 200
    show_bearish: bool = True
    show_bullish: bool = True
    stop_loss_atr: PositiveFloat = 1.0
    take_profit_atr: PositiveFloat = 2.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class ThreeLineStrikeAtrEma(Strategy):
    """Trade two-hour Three Line Strike reversals filtered by a close EMA."""

    def __init__(self, config: ThreeLineStrikeAtrEmaConfig) -> None:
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
        # Pine's ta.atr uses Wilder smoothing.
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._ema: float | None = None
        self._bars_seen = 0
        self._prior_candles: list[tuple[float, float]] = []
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
        if not self.atr.initialized or self._bars_seen < int(self.config.ema_period):
            return

        side = None
        if signal.bullish:
            side = OrderSide.BUY
        elif signal.bearish:
            side = OrderSide.SELL
        if side is None:
            return

        close = bar.close.as_double()
        if not positions:
            if self._has_pending_orders():
                return
            self._clear_protective_orders()
            self._enter_with_protection(side, close, self.atr.value)
            return

        position = positions[0]
        same_direction = (position.is_long and side == OrderSide.BUY) or (
            position.is_short and side == OrderSide.SELL
        )
        if same_direction:
            self._replace_protection(is_long=position.is_long, bar=bar)
            return

        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_protective_orders()
        # Open the opposite side only after the close fills and no opening order is pending.
        self._deferred_entry = (side, close, self.atr.value)

    def _update_signal(self, bar: Bar) -> ThreeLineStrikeSignal:
        """Update indicators and candle history, then return the closed-bar signal."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self._ema = next_ema(
            previous=self._ema,
            close=close,
            period=int(self.config.ema_period),
        )
        self._bars_seen += 1

        signal = ThreeLineStrikeSignal(bearish=False, bullish=False)
        if len(self._prior_candles) == 3:
            signal = three_line_strike_signal(
                current_open=open_price,
                current_close=close,
                prior_candles=tuple(reversed(self._prior_candles)),
                ema=self._ema,
                show_bearish=self.config.show_bearish,
                show_bullish=self.config.show_bullish,
            )
        self._prior_candles.append((open_price, close))
        self._prior_candles = self._prior_candles[-3:]
        return signal

    def _protection_prices(self, *, is_long: bool, bar: Bar) -> ExitPrices:
        """Return protection prices from the bar close and the current initialized ATR."""
        return exit_prices(
            is_long=is_long,
            close=bar.close.as_double(),
            atr=self.atr.value,
            stop_loss_atr=float(self.config.stop_loss_atr),
            take_profit_atr=float(self.config.take_profit_atr),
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

    def _replace_protection(self, *, is_long: bool, bar: Bar) -> None:
        """Match Pine's repeated strategy.exit call on a same-side signal."""
        if self._stop_order is None or self._take_profit_order is None:
            return
        assert self.instrument is not None
        prices = self._protection_prices(is_long=is_long, bar=bar)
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
        self._ema = None
        self._bars_seen = 0
        self._prior_candles.clear()
        self._clear_protective_orders()
