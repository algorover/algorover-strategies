from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class SignalDecision:
    """Describe one completed bar's entry signal and dynamic exit levels."""

    side: OrderSide | None
    long_stop: float
    long_take_profit: float
    short_stop: float
    short_take_profit: float


class SmaSignalEngine:
    """Reproduce Pine SMA crossover and confirmation semantics on completed bars."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        confirmation_lookback: int,
        stop_lookback: int,
        risk_reward_ratio: float,
    ) -> None:
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.confirmation_lookback = confirmation_lookback
        self.stop_lookback = stop_lookback
        self.risk_reward_ratio = risk_reward_ratio
        history_size = max(slow_period, confirmation_lookback, stop_lookback)
        self.closes: deque[float] = deque(maxlen=history_size)
        self.highs: deque[float] = deque(maxlen=history_size)
        self.lows: deque[float] = deque(maxlen=history_size)
        self.slow_values: deque[float] = deque(maxlen=confirmation_lookback)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None

    def update(self, high: float, low: float, close: float) -> SignalDecision | None:
        """Consume one bar and return levels plus an optional entry side when ready."""
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        if len(self.closes) < self.slow_period:
            return None

        close_values = list(self.closes)
        fast = sum(close_values[-self.fast_period :]) / self.fast_period
        slow = sum(close_values[-self.slow_period :]) / self.slow_period
        self.slow_values.append(slow)
        bullish_cross = (
            self.previous_fast is not None
            and self.previous_slow is not None
            and fast > slow
            and self.previous_fast <= self.previous_slow
        )
        bearish_cross = (
            self.previous_fast is not None
            and self.previous_slow is not None
            and fast < slow
            and self.previous_fast >= self.previous_slow
        )
        self.previous_fast = fast
        self.previous_slow = slow

        recent_low = min(list(self.lows)[-self.stop_lookback :])
        recent_high = max(list(self.highs)[-self.stop_lookback :])
        long_risk = close - recent_low
        short_risk = recent_high - close
        side: OrderSide | None = None
        if len(self.slow_values) == self.confirmation_lookback:
            breakout_up = close > max(self.slow_values)
            breakout_down = close < min(self.slow_values)
            retest_up = min(list(self.lows)[-self.confirmation_lookback :]) > slow
            retest_down = max(list(self.highs)[-self.confirmation_lookback :]) < slow
            if bullish_cross and breakout_up and retest_up:
                side = OrderSide.BUY
            elif bearish_cross and breakout_down and retest_down:
                side = OrderSide.SELL

        return SignalDecision(
            side=side,
            long_stop=recent_low,
            long_take_profit=close + long_risk * self.risk_reward_ratio,
            short_stop=recent_high,
            short_take_profit=close - short_risk * self.risk_reward_ratio,
        )


STRATEGY_SLUG = "dynamic-support-resistance-sma-crossover"


class DynamicSupportResistanceSmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults of FMZ strategy 489288."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 10
    slow_period: PositiveInt = 20
    confirmation_lookback: PositiveInt = 3
    stop_lookback: PositiveInt = 10
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DynamicSupportResistanceSmaCrossover(Strategy):
    """Long-short SMA crossover strategy with source-compatible dynamic brackets.

    Managed runtime contract: one netting position. The bracket parent is sized by
    the shared capital-fraction decision against the Runtime exposure snapshot; its
    stop-loss and take-profit children are reduce-only. A reversal cancels the
    children, closes reduce-only, and opens the new bracket only once flat with no
    working orders.

    Restart protection (2026-09-26): every live bar, a net position without an open
    (or in-flight) reduce-only stop gets a reduce-only stop and target re-submitted at
    this bar's source levels (``stop_lookback`` low/high and ``risk_reward_ratio``);
    before the levels are ready, without a single strategy position record, or when
    that stop is already crossed, the position is closed through a reduce-only exit
    latch that blocks entries until flat with nothing pending. Re-created legs left
    once flat are cancelled.
    """

    def __init__(self, config: DynamicSupportResistanceSmaCrossoverConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 60 * 60:
            raise ValueError("bar_type must use the source one-hour timeframe")
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.warmup_days * 24 < config.slow_period + config.confirmation_lookback - 1:
            raise ValueError("warmup_days does not cover indicator initialization")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self.latest_close: float | None = None
        self.pending_reversal: tuple[OrderSide, SignalDecision] | None = None
        self._exit_pending = False

    def _new_signal_engine(self) -> SmaSignalEngine:
        """Build a fresh source-compatible signal engine."""
        return SmaSignalEngine(
            fast_period=self.config.fast_period,
            slow_period=self.config.slow_period,
            confirmation_lookback=self.config.confirmation_lookback,
            stop_lookback=self.config.stop_lookback,
            risk_reward_ratio=self.config.risk_reward_ratio,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._update_signal(bar)
        if self._restart_guard(decision) or decision is None:
            return

        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        position = positions[0] if positions else None
        if position is not None:
            self._refresh_exit_orders(position.is_long, decision)

        if decision.side is None:
            return
        if position is None:
            if not self._has_active_orders():
                self._submit_bracket(decision.side, decision)
            return
        same_direction = (position.is_long and decision.side == OrderSide.BUY) or (
            position.is_short and decision.side == OrderSide.SELL
        )
        if same_direction:
            return

        # Pine reverses an opposite position; submit the new bracket after the close fill.
        self.pending_reversal = (decision.side, decision)
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_signal(self, bar: Bar) -> SignalDecision | None:
        """Update indicators and return the source decision for one bar."""
        self.latest_close = bar.close.as_double()
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=self.latest_close,
        )

    def _restart_guard(self, decision: SignalDecision | None) -> bool:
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
            o.is_reduce_only and o.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
            for o in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        if len(positions) != 1 or positions[0].is_long != is_long or decision is None:
            return self._latch_exit()
        stop = decision.long_stop if is_long else decision.short_stop
        target = decision.long_take_profit if is_long else decision.short_take_profit
        close = self.latest_close
        if close is None or stop <= 0.0 or (close <= stop if is_long else close >= stop):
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
        self.pending_reversal = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_active_orders():
            return True
        self._exit_pending = False
        return False

    def _has_active_orders(self) -> bool:
        """Return whether this strategy owns any open or inflight order."""
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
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

    def _submit_bracket(self, side: OrderSide, decision: SignalDecision) -> None:
        """Submit one market entry with linked stop-loss and take-profit children."""
        assert self.instrument is not None
        if self.latest_close is None:
            return
        quantity = self._qty(self.latest_close)
        if quantity is None:
            return
        stop = decision.long_stop if side == OrderSide.BUY else decision.short_stop
        target = decision.long_take_profit if side == OrderSide.BUY else decision.short_take_profit
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(target),
            sl_trigger_price=self.instrument.make_price(stop),
        )

    def _refresh_exit_orders(self, is_long: bool, decision: SignalDecision) -> None:
        """Move open bracket children to the levels recalculated by Pine on this bar."""
        assert self.instrument is not None
        stop = decision.long_stop if is_long else decision.short_stop
        target = decision.long_take_profit if is_long else decision.short_take_profit
        stop_price = self.instrument.make_price(stop)
        target_price = self.instrument.make_price(target)
        for order in self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            if order.order_type == OrderType.STOP_MARKET and order.trigger_price != stop_price:
                self.modify_order(order, trigger_price=stop_price)
            elif order.order_type == OrderType.LIMIT and order.price != target_price:
                self.modify_order(order, price=target_price)

    def on_position_closed(self, event) -> None:
        """Complete a source-style reversal once the prior position has closed."""
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        """Open the reversal bracket only when flat with no working orders."""
        if self.pending_reversal is None:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_active_orders():
            return
        side, decision = self.pending_reversal
        self.pending_reversal = None
        self._submit_bracket(side, decision)

    def on_stop(self) -> None:
        self.pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self.latest_close = None
        self.pending_reversal = None
        self._exit_pending = False
