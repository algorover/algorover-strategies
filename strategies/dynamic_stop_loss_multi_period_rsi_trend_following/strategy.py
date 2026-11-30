from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-stop-loss-multi-period-rsi-trend-following"


def crossed_over(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def crossed_under(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""
    return previous_fast >= previous_slow and fast < slow


def entry_direction(
    *,
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    rsi: float,
) -> OrderSide | None:
    """Return the source entry side after applying its strict RSI limits."""
    if crossed_over(
        previous_fast_ema,
        previous_slow_ema,
        fast_ema,
        slow_ema,
    ) and rsi < 70.0:
        return OrderSide.BUY
    if crossed_under(
        previous_fast_ema,
        previous_slow_ema,
        fast_ema,
        slow_ema,
    ) and rsi > 30.0:
        return OrderSide.SELL
    return None


def exit_levels(
    *,
    side: OrderSide,
    close: float,
    atr: float,
    stop_loss_multiplier: float,
    take_profit_multiplier: float,
) -> tuple[float, float]:
    """Return the source ``(stop_loss, take_profit)`` prices for an entry bar."""
    if side == OrderSide.BUY:
        return (
            close - atr * stop_loss_multiplier,
            close + atr * take_profit_multiplier,
        )
    return (
        close + atr * stop_loss_multiplier,
        close - atr * take_profit_multiplier,
    )


class DynamicStopLossMultiPeriodRsiTrendFollowingConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    """Configuration preserving the signal and exit inputs of FMZ strategy 474052.

    The source sizing inputs (account balance 28.37, risk 0.015, stop percentage 0.015,
    leverage 2) always produced a fixed 56.74 settlement-currency notional; V3 maps that
    to ``order_fraction`` of ``initial_capital`` and removes those inputs.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_multiplier: PositiveFloat = 4.0
    stop_loss_multiplier: PositiveFloat = 2.0
    rsi_period: PositiveInt = 14
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 21
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0005674
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00068088
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicStopLossMultiPeriodRsiTrendFollowing(Strategy):
    """Daily EMA crossover and RSI strategy ported from FMZ strategy 474052.

    Completed bars update all indicators before signal evaluation. A signal
    submits one market bracket whose quantity and exit prices use the signal
    bar close, matching the source expressions. The source exposes an ATR
    multiplier input but never references it in an executable expression, so
    the value remains represented in configuration without changing behavior.

    The bracket entry goes only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An opposite signal cancels the bracket children and
    closes reduce-only first; the new bracket opens only in ``on_position_closed`` once
    flat with no pending orders. The resting ATR stop child remains the loss exit; a
    position left without any working protective order is closed and the exit latches
    (cancel open orders, keep closing reduce-only) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal
    and unprotected-position exit latch.
    """

    def __init__(
        self,
        config: DynamicStopLossMultiPeriodRsiTrendFollowingConfig,
    ) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_multiplier < 0.1:
            raise ValueError("stop_loss_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.atr = AverageTrueRange(
            config.atr_period,
            ma_type=MovingAverageType.WILDER,
        )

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous = self._indicator_state()
        self._update_indicators(bar)
        current = self._indicator_state()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._has_pending_orders()):
            # A position without its bracket children is closed rather than held unprotected.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if previous is None or current is None:
            return

        side = entry_direction(
            previous_fast_ema=previous[0],
            previous_slow_ema=previous[1],
            fast_ema=current[0],
            slow_ema=current[1],
            rsi=current[2],
        )
        if side is None:
            return

        same_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if same_side or (not is_long and not is_short and self._has_pending_orders()):
            return

        close = bar.close.as_double()
        stop_loss, take_profit = exit_levels(
            side=side,
            close=close,
            atr=current[3],
            stop_loss_multiplier=float(self.config.stop_loss_multiplier),
            take_profit_multiplier=float(self.config.take_profit_multiplier),
        )
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop_loss, take_profit)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(side=side, price=close, stop_loss=stop_loss, take_profit=take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop_loss, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side=side, price=price, stop_loss=stop_loss, take_profit=take_profit)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.rsi.update_raw(close)
        self.atr.update_raw(high, low, close)

    def _indicator_state(self) -> tuple[float, float, float, float] | None:
        """Return ready values as fast EMA, slow EMA, RSI, and ATR."""
        if not (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.rsi.initialized
            and self.atr.initialized
        ):
            return None
        return (
            float(self.fast_ema.value),
            float(self.slow_ema.value),
            float(self.rsi.value),
            float(self.atr.value),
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

    def _submit_entry(
        self,
        *,
        side: OrderSide,
        price: float,
        stop_loss: float,
        take_profit: float,
    ) -> None:
        """Submit one managed-size market entry with linked stop-loss and take-profit exits."""
        assert self.instrument is not None
        try:
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Entry bracket rejected by instrument precision: {exc}")
            return
        order_quantity = self._quantity(price)
        if order_quantity is None:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=order_quantity,
            tp_price=target_price,
            tp_post_only=False,
            sl_trigger_price=stop_price,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.rsi.reset()
        self.atr.reset()
        self._exit_pending = False
        self._deferred_entry = None
