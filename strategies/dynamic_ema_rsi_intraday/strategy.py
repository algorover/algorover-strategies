from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-ema-rsi-intraday"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


def crossover_direction(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
    rsi: float,
) -> int:
    """Return 1 for a confirmed bullish cross, -1 for a confirmed bearish cross, or 0."""
    crossed_above = previous_fast <= previous_slow and current_fast > current_slow
    crossed_below = previous_fast >= previous_slow and current_fast < current_slow
    if crossed_above and rsi > 50.0:
        return 1
    if crossed_below and rsi < 50.0:
        return -1
    return 0


def crossover_exit_direction(
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> int:
    """Return the raw EMA cross direction used to close an opposing position."""
    if previous_fast <= previous_slow and current_fast > current_slow:
        return 1
    if previous_fast >= previous_slow and current_fast < current_slow:
        return -1
    return 0


def bracket_prices(
    side: OrderSide,
    close: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return the source stop and take-profit prices as a two-item tuple."""
    if side == OrderSide.BUY:
        return (
            close * (1.0 - stop_loss_percent / 100.0),
            close * (1.0 + take_profit_percent / 100.0),
        )
    return (
        close * (1.0 + stop_loss_percent / 100.0),
        close * (1.0 - take_profit_percent / 100.0),
    )


class DynamicEmaRsiIntradayConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 12
    ema_slow_period: PositiveInt = 26
    rsi_period: PositiveInt = 14
    # These source inputs are retained even though its entry logic uses a fixed RSI level of 50.
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stop_loss_percent: PositiveFloat = 1.0
    take_profit_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 49999.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000400008
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00048001
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicEmaRsiIntraday(Strategy):
    """Dual-EMA crossover strategy with RSI confirmation and fixed-price brackets.

    Managed runtime contract: one netting position. The bracket entry is sized
    by the shared capital-fraction decision against the Runtime exposure
    snapshot; its stop-loss and take-profit legs are reduce-only. An opposing
    cross cancels orders and closes reduce-only first; a confirmed reversal
    entry opens only once the strategy is flat with no working orders, and is
    dropped if that does not happen before the next bar.

    Restart protection (2026-09-26): every live bar, a net position without an open
    (or in-flight) reduce-only stop gets its stop and target re-submitted from the
    cached position's ``avg_px_open`` with ``stop_loss_percent`` /
    ``take_profit_percent``; without a single strategy position record, or when that
    stop is already crossed, the position is closed through a reduce-only exit latch
    that blocks entries until flat with nothing pending. Re-created legs left once
    flat are cancelled.
    """

    def __init__(self, config: DynamicEmaRsiIntradayConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in (0, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._update_indicators(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._restart_guard(bar.close.as_double()):
            return
        if not self._indicators_ready() or self._has_inflight_orders():
            return

        current_fast = float(self._ema_fast.value)
        current_slow = float(self._ema_slow.value)
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        if previous_fast is None or previous_slow is None:
            return

        raw_cross = crossover_exit_direction(
            previous_fast,
            previous_slow,
            current_fast,
            current_slow,
        )
        entry_cross = crossover_direction(
            previous_fast,
            previous_slow,
            current_fast,
            current_slow,
            float(self._rsi.value),
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if raw_cross > 0 and is_short:
            if entry_cross > 0:
                self._pending_reversal = (OrderSide.BUY, bar.close.as_double())
            self._close_position()
        elif raw_cross < 0 and is_long:
            if entry_cross < 0:
                self._pending_reversal = (OrderSide.SELL, bar.close.as_double())
            self._close_position()
        elif entry_cross > 0 and not is_long:
            self._submit_entry(OrderSide.BUY, bar.close.as_double())
        elif entry_cross < 0 and not is_short:
            self._submit_entry(OrderSide.SELL, bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> None:
        if self._ema_fast.initialized and self._ema_slow.initialized:
            self._previous_fast = float(self._ema_fast.value)
            self._previous_slow = float(self._ema_slow.value)
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)

    def _indicators_ready(self) -> bool:
        return self._ema_fast.initialized and self._ema_slow.initialized and self._rsi.initialized

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        stop, take_profit = bracket_prices(
            OrderSide.BUY if is_long else OrderSide.SELL,
            entry,
            float(self.config.stop_loss_percent),
            float(self.config.take_profit_percent),
        )
        if close <= stop if is_long else close >= stop:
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
        if take_profit > 0.0:
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=instrument_id,
                    order_side=exit_side,
                    quantity=quantity,
                    price=self.instrument.make_price(take_profit),
                    reduce_only=True,
                ),
            )
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        """Open a reversal only once actually flat with no working orders."""
        pending = self._pending_reversal
        if pending is None:
            return
        instrument_id = self.config.instrument_id
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            return
        if self._has_pending():
            return
        self._pending_reversal = None
        self._submit_entry(*pending)

    def _close_position(self) -> None:
        # Cancel the source bracket before sending the market close on an opposing cross.
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _submit_entry(self, side: OrderSide, close: float) -> None:
        if self.instrument is None:
            return
        quantity = self._quantity(close)
        if quantity is None:
            return
        stop_price, take_profit_price = bracket_prices(
            side,
            close,
            float(self.config.stop_loss_percent),
            float(self.config.take_profit_percent),
        )

        # The returned order list links entry, stop, and take-profit as one bracket.
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=self.instrument.make_price(stop_price),
            tp_price=self.instrument.make_price(take_profit_price),
        )

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._pending_reversal = None
        self._exit_pending = False
