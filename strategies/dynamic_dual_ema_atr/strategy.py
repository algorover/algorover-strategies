from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_crossover_signal(
    *,
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
    close: float,
) -> tuple[bool, bool]:
    """Return ``(buy, sell)`` using the source's strict close confirmation."""
    if previous_fast is None or previous_slow is None:
        return False, False
    buy = previous_fast <= previous_slow and fast > slow and close > fast and close > slow
    sell = previous_fast >= previous_slow and fast < slow and close < fast and close < slow
    return buy, sell


def bracket_prices(
    *,
    close: float,
    atr: float,
    stop_loss_multiplier: float,
    risk_reward_ratio: float,
    is_long: bool,
) -> tuple[float, float]:
    """Return ``(stop_loss, take_profit)`` from the signal bar close."""
    risk = atr * stop_loss_multiplier
    if is_long:
        return close - risk, close + risk * risk_reward_ratio
    return close + risk, close - risk * risk_reward_ratio


STRATEGY_SLUG = "dynamic-dual-ema-atr"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class DynamicDualEmaAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-EMA strategy with ATR brackets."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 15
    atr_period: PositiveInt = 14
    risk_reward_ratio: PositiveFloat = 1.5
    stop_loss_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186018
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.23
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicDualEmaAtr(Strategy):
    """Trade confirmed EMA crosses with fixed ATR stop and target brackets.

    The signal is evaluated at bar close. A market entry is then submitted with
    stop-loss and take-profit children whose prices are frozen from that signal
    bar, matching the Pine strategy's ``strategy.entry`` and ``strategy.exit``
    lifecycle.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot. An opposite signal cancels the open bracket and
    closes the position reduce-only first, then opens the new bracket only in
    ``on_position_closed`` once the account is flat with no pending orders (previously
    the close and the new bracket were submitted together). The reduce-only ATR
    stop-loss child of each bracket is the loss exit.

    Restart protection: every live bar, a net position without an open (or in-flight)
    reduce-only stop gets its stop and target re-submitted from the cached position's
    ``avg_px_open`` with stop_loss_multiplier x current ATR; without ATR, a single
    strategy position record, or when that stop is already crossed, the position is
    closed through a reduce-only exit latch that blocks entries until flat with
    nothing pending. Re-created legs left once flat are cancelled.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (fixed trade_size mapped
    to order_fraction) and close-then-open reversal. 2026-09-26: restart stop
    re-creation and exit latch.
    """

    def __init__(self, config: DynamicDualEmaAtrConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.atr = AverageTrueRange(config.atr_period)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy, sell = self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._restart_guard(bar.close.as_double()):
            return
        if not (buy or sell) or self._has_inflight_orders():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (buy and is_long) or (sell and is_short):
            return
        side = OrderSide.BUY if buy else OrderSide.SELL
        close = bar.close.as_double()
        atr = float(self.atr.value)
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter_with_bracket(side=side, close=close, atr=atr)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, atr = self._deferred_entry
        self._deferred_entry = None
        if not self._is_flat() or self._has_pending():
            return
        self._enter_with_bracket(side=side, close=close, atr=atr)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        inflight = self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if not (is_long or is_short):
            # Flat: reduce-only legs left by a re-created stop/target are orphans.
            if open_orders and not inflight and all(o.is_reduce_only for o in open_orders):
                for order in open_orders:
                    self.cancel_order(order)
            return False
        if inflight or any(
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long or not self.atr.initialized:
            return self._latch_exit()
        stop, target = bracket_prices(
            close=entry,
            atr=float(self.atr.value),
            stop_loss_multiplier=float(self.config.stop_loss_multiplier),
            risk_reward_ratio=float(self.config.risk_reward_ratio),
            is_long=is_long,
        )
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        quantity = positions[0].quantity
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=instrument_id,
                order_side=exit_side,
                quantity=quantity,
                trigger_price=self.instrument.make_price(stop),
                reduce_only=True,
            ),
        )
        if target > 0.0:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=instrument_id,
                    order_side=exit_side,
                    quantity=quantity,
                    price=self.instrument.make_price(target),
                    reduce_only=True,
                ),
            )
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return the current ``(buy, sell)`` signal."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.atr.update_raw(high, low, close)
        if not (self.fast_ema.initialized and self.slow_ema.initialized and self.atr.initialized):
            return False, False

        signal = ema_crossover_signal(
            previous_fast=self._previous_fast,
            previous_slow=self._previous_slow,
            fast=self.fast_ema.value,
            slow=self.slow_ema.value,
            close=close,
        )
        self._previous_fast = self.fast_ema.value
        self._previous_slow = self.slow_ema.value
        return signal

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_with_bracket(self, *, side: OrderSide, close: float, atr: float) -> bool:
        """Submit one managed-size market entry with linked reduce-only stop and target."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return False
        stop_loss, take_profit = bracket_prices(
            close=close,
            atr=atr,
            stop_loss_multiplier=float(self.config.stop_loss_multiplier),
            risk_reward_ratio=float(self.config.risk_reward_ratio),
            is_long=side == OrderSide.BUY,
        )
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=self.instrument.make_price(stop_loss),
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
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
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._deferred_entry = None
        self._exit_pending = False
