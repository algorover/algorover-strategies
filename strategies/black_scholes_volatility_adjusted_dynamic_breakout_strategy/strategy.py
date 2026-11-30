from __future__ import annotations

from collections import deque
from datetime import timedelta
import math
import statistics

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ volatility-adjusted breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    chart_res_minutes: PositiveInt = 1
    vol_lookback: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    max_total_exposure_fraction: PositiveFloat = 1.0
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class BlackScholesVolatilityAdjustedDynamicBreakoutStrategy(Strategy):
    """Trade close breakouts beyond a rolling log-return volatility band.

    The FMZ annualization and single-period scaling factors cancel exactly, but
    both operations remain explicit here to preserve the source calculation.
    Entry brackets provide the source stop and take-profit orders, and their
    prices are moved to percentages of each completed bar close while a
    position remains open.
    """

    def __init__(
        self,
        config: BlackScholesVolatilityAdjustedDynamicBreakoutStrategyConfig,
    ) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._previous_close: float | None = None
        self._log_returns: deque[float] = deque(maxlen=config.vol_lookback)
        self._stop_order = None
        self._take_profit_order = None
        self._pending_side: OrderSide | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_returns(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        long_signal, short_signal = self._update_returns(close)
        self._refresh_exit_prices(close)

        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return

        if self._pending_side is not None:
            if self.portfolio.is_flat(self.config.instrument_id):
                side = self._pending_side
                self._pending_side = None
                self._submit_entry_bracket(side, close)
            return

        if long_signal:
            if self.portfolio.is_net_long(self.config.instrument_id):
                return
            if self._reverse_if_needed(OrderSide.BUY):
                return
            self._submit_entry_bracket(OrderSide.BUY, close)
        elif short_signal:
            if self.portfolio.is_net_short(self.config.instrument_id):
                return
            if self._reverse_if_needed(OrderSide.SELL):
                return
            self._submit_entry_bracket(OrderSide.SELL, close)

    def _update_returns(self, close: float) -> tuple[bool, bool]:
        """Update rolling state and return ``(long_signal, short_signal)``."""

        previous_close = self._previous_close
        self._previous_close = close
        if previous_close is None or previous_close <= 0.0 or close <= 0.0:
            return False, False

        self._log_returns.append(math.log(close / previous_close))
        if len(self._log_returns) < self.config.vol_lookback:
            return False, False

        upper, lower = self._thresholds(
            previous_close=previous_close,
            log_returns=self._log_returns,
            chart_res_minutes=self.config.chart_res_minutes,
        )
        return close > upper, close < lower

    @staticmethod
    def _thresholds(
        previous_close: float,
        log_returns,
        chart_res_minutes: int,
    ) -> tuple[float, float]:
        """Return ``(upper_threshold, lower_threshold)`` for the current bar."""

        periods_per_year = (252.0 * 390.0) / chart_res_minutes
        volatility = statistics.pstdev(log_returns) * math.sqrt(periods_per_year)
        expected_move = previous_close * volatility * math.sqrt(1.0 / periods_per_year)
        return previous_close + expected_move, previous_close - expected_move

    @staticmethod
    def _exit_prices(
        close: float,
        side: OrderSide,
        stop_loss_pct: float,
        take_profit_pct: float,
    ) -> tuple[float, float]:
        """Return ``(stop_price, take_profit_price)`` for an open side."""

        stop_fraction = stop_loss_pct / 100.0
        take_fraction = take_profit_pct / 100.0
        if side == OrderSide.BUY:
            return close * (1.0 - stop_fraction), close * (1.0 + take_fraction)
        return close * (1.0 + stop_fraction), close * (1.0 - take_fraction)

    def _reverse_if_needed(self, entry_side: OrderSide) -> bool:
        is_opposite = (
            entry_side == OrderSide.BUY
            and self.portfolio.is_net_short(self.config.instrument_id)
        ) or (
            entry_side == OrderSide.SELL
            and self.portfolio.is_net_long(self.config.instrument_id)
        )
        if not is_opposite:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._pending_side = entry_side
        return True

    def _submit_entry_bracket(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self._managed_quantity(close)
            if quantity is None:
                return
            stop_value, take_value = self._exit_prices(
                close,
                side,
                self.config.stop_loss_pct,
                self.config.take_profit_pct,
            )
            stop_price = self.instrument.make_price(stop_value)
            take_price = self.instrument.make_price(take_value)
        except ValueError:
            self.log.warning("Order quantity or exit price is invalid for the instrument")
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=take_price,
            sl_trigger_price=stop_price,
            tp_post_only=False,
        )
        _, self._stop_order, self._take_profit_order = order_list.orders

    def _managed_quantity(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="black-scholes-volatility-adjusted-dynamic-breakout-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="black-scholes-volatility-adjusted-dynamic-breakout-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def _refresh_exit_prices(self, close: float) -> None:
        if self.instrument is None:
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            side = OrderSide.BUY
        elif self.portfolio.is_net_short(self.config.instrument_id):
            side = OrderSide.SELL
        else:
            return

        stop_value, take_value = self._exit_prices(
            close,
            side,
            self.config.stop_loss_pct,
            self.config.take_profit_pct,
        )
        stop_price = self.instrument.make_price(stop_value)
        take_price = self.instrument.make_price(take_value)
        if self._stop_order is not None and self._stop_order.is_open:
            if self._stop_order.trigger_price != stop_price:
                self.modify_order(self._stop_order, trigger_price=stop_price)
        if self._take_profit_order is not None and self._take_profit_order.is_open:
            if self._take_profit_order.price != take_price:
                self.modify_order(self._take_profit_order, price=take_price)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._log_returns.clear()
        self._stop_order = None
        self._take_profit_order = None
        self._pending_side = None
