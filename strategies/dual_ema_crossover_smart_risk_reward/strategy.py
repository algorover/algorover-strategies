from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-crossover-smart-risk-reward"


class DualEmaCrossoverSmartRiskRewardConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 15
    long_ema_length: PositiveInt = 50
    stop_lookback: PositiveInt = 2
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DualEmaCrossoverSmartRiskReward(Strategy):
    """Trade both directions on a dual-EMA crossover with price brackets.

    The port preserves FMZ strategy 474958 on daily close bars. A bullish
    crossover enters long and a bearish crossover enters short. Stops use the
    extreme open from the completed bars immediately before the signal bar;
    take profit is the configured multiple of the signal-close risk.

    Managed runtime: every opening order is sized by ``capital_fraction_decision`` against
    the Runtime exposure snapshot. A reversal closes the open side reduce-only first and
    defers the new entry (with its bracket levels) until ``on_position_closed`` proves the
    account flat with no pending orders. The source stop/target bracket is kept; a hit, or
    a position with no known bracket levels (e.g. after a restart), latches a reduce-only
    exit (cancel orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces balance x
    notional_fraction; close-then-open reversal; bracket exit latch, fail-closed levels.
    """

    def __init__(self, config: DualEmaCrossoverSmartRiskRewardConfig) -> None:
        super().__init__(config)
        if config.short_ema_length >= config.long_ema_length:
            raise ValueError("short_ema_length must be less than long_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_length))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_length))
        self._prior_short: float | None = None
        self._prior_long: float | None = None
        self._prior_opens: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(
                open_price=data.open.as_double(),
                close_price=data.close.as_double(),
                trade=False,
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        direction, stop_price, take_profit_price = self._advance(
            open_price=bar.open.as_double(),
            close_price=bar.close.as_double(),
            trade=True,
        )
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._bracket_hit(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
            )
        ):
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if direction == 0 or self._has_pending():
            return
        if direction > 0 and is_long:
            return
        if direction < 0 and is_short:
            return

        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop_price, take_profit_price)
            self._clear_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, stop_price, take_profit_price)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop_price, take_profit_price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop_price, take_profit_price)

    def _open(self, side: OrderSide, price: float, stop_price: float, take_profit_price: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop_price
            self._take_profit_price = take_profit_price

    def _advance(
        self,
        *,
        open_price: float,
        close_price: float,
        trade: bool,
    ) -> tuple[int, float, float]:
        """Advance indicators and return direction, stop, and target prices."""
        prior_opens = tuple(self._prior_opens)
        self._short_ema.update_raw(close_price)
        self._long_ema.update_raw(close_price)

        direction = 0
        stop_price = 0.0
        take_profit_price = 0.0
        if (
            trade
            and self._short_ema.initialized
            and self._long_ema.initialized
            and self._prior_short is not None
            and self._prior_long is not None
        ):
            current_short = float(self._short_ema.value)
            current_long = float(self._long_ema.value)
            direction = self._cross_direction(
                self._prior_short,
                self._prior_long,
                current_short,
                current_long,
            )
            if direction != 0 and len(prior_opens) == int(self.config.stop_lookback):
                stop_price, take_profit_price = self._risk_levels(
                    direction=direction,
                    close_price=close_price,
                    prior_opens=prior_opens,
                    risk_reward_ratio=float(self.config.risk_reward_ratio),
                )
            else:
                direction = 0

        if self._short_ema.initialized:
            self._prior_short = float(self._short_ema.value)
        if self._long_ema.initialized:
            self._prior_long = float(self._long_ema.value)
        self._prior_opens.append(open_price)
        return direction, stop_price, take_profit_price

    @staticmethod
    def _cross_direction(
        prior_short: float,
        prior_long: float,
        current_short: float,
        current_long: float,
    ) -> int:
        """Return 1 for crossover, -1 for crossunder, and 0 otherwise."""
        if prior_short <= prior_long and current_short > current_long:
            return 1
        if prior_short >= prior_long and current_short < current_long:
            return -1
        return 0

    @staticmethod
    def _risk_levels(
        *,
        direction: int,
        close_price: float,
        prior_opens: Sequence[float],
        risk_reward_ratio: float,
    ) -> tuple[float, float]:
        """Return the FMZ absolute stop and take-profit prices."""
        if direction > 0:
            stop_price = float(min(prior_opens))
            target = close_price + risk_reward_ratio * (close_price - stop_price)
            return stop_price, target
        stop_price = float(max(prior_opens))
        target = close_price - risk_reward_ratio * (stop_price - close_price)
        return stop_price, target

    def _bracket_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            # A position without known bracket levels fails closed.
            return True
        if is_long:
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            target_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            return stop_hit or target_hit
        stop_hit = self._stop_price > 0.0 and high >= self._stop_price
        target_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or target_hit

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._short_ema.reset()
        self._long_ema.reset()
        self._prior_short = None
        self._prior_long = None
        self._prior_opens.clear()
        self._clear_brackets()
