from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "double-supertrend-multi-step-take-profit"


TradeDirection = Literal["Long", "Short", "Both"]
PositionSide = Literal["flat", "long", "short"]
SignalAction = Literal["buy", "sell", "close", "hold"]


class PineAtrState:
    """Reproduce the Wilder ATR seed and recursive smoothing used by Pine."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        self.period = period
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Consume one bar and return ATR, or None before the seed is ready."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        self.true_ranges.append(true_range)
        if len(self.true_ranges) < self.period:
            return None
        if self.value is None:
            self.value = sum(self.true_ranges) / self.period
        else:
            self.value = (self.value * (self.period - 1) + true_range) / self.period
        return self.value

    def reset(self) -> None:
        """Clear all rolling values while preserving the configured period."""
        self.__init__(self.period)


class PineSupertrendState:
    """Reproduce `ta.supertrend`, including Pine's negative bullish direction."""

    def __init__(self, period: int, factor: float) -> None:
        if factor <= 0:
            raise ValueError("Supertrend factor must be positive")
        self.atr = PineAtrState(period)
        self.factor = factor
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction = 1

    def update(self, high: float, low: float, close: float) -> int:
        """Consume one bar and return `-1` for bullish or `1` for bearish."""
        previous_close = self.atr.previous_close
        atr_was_ready = self.atr.value is not None
        atr = self.atr.update(high, low, close)
        if atr is None:
            return self.direction

        midpoint = (high + low) / 2.0
        raw_upper = midpoint + self.factor * atr
        raw_lower = midpoint - self.factor * atr
        previous_upper = self.upper_band if self.upper_band is not None else raw_upper
        previous_lower = self.lower_band if self.lower_band is not None else raw_lower

        if previous_close is None or not (raw_lower > previous_lower or previous_close < previous_lower):
            self.lower_band = previous_lower
        else:
            self.lower_band = raw_lower
        if previous_close is None or not (raw_upper < previous_upper or previous_close > previous_upper):
            self.upper_band = previous_upper
        else:
            self.upper_band = raw_upper

        if not atr_was_ready or self.supertrend is None:
            self.direction = 1
        elif self.supertrend == previous_upper:
            self.direction = -1 if close > self.upper_band else 1
        else:
            self.direction = 1 if close < self.lower_band else -1
        self.supertrend = self.lower_band if self.direction == -1 else self.upper_band
        return self.direction

    def reset(self) -> None:
        """Clear all recursive values while preserving numeric parameters."""
        self.__init__(self.atr.period, self.factor)


def decide_signal_action(
    direction_1: int,
    direction_2: int,
    trade_direction: TradeDirection,
    position_side: PositionSide,
) -> SignalAction:
    """Map both Pine directions and the current position to one order action."""
    if trade_direction not in {"Long", "Short", "Both"}:
        raise ValueError("Trade direction must be Long, Short, or Both")
    bullish = direction_1 < 0 and direction_2 < 0
    bearish = direction_1 > 0 and direction_2 > 0
    if bullish:
        if position_side == "short":
            return "buy" if trade_direction in {"Long", "Both"} else "close"
        if position_side == "flat" and trade_direction in {"Long", "Both"}:
            return "buy"
    if bearish:
        if position_side == "long":
            return "sell" if trade_direction in {"Short", "Both"} else "close"
        if position_side == "flat" and trade_direction in {"Short", "Both"}:
            return "sell"
    return "hold"


class DoubleSupertrendMultiStepTakeProfitStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ 454736 strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period_1: PositiveInt = 10
    factor_1: PositiveFloat = 3.0
    atr_period_2: PositiveInt = 5
    factor_2: PositiveFloat = 4.0
    use_take_profit: bool = True
    take_profit_percent_1: PositiveFloat = 6.0
    take_profit_percent_2: PositiveFloat = 12.0
    take_profit_percent_3: PositiveFloat = 18.0
    take_profit_percent_4: PositiveFloat = 50.0
    take_profit_amount_1: float = 12.0
    take_profit_amount_2: float = 8.0
    take_profit_amount_3: float = 4.0
    take_profit_amount_4: float = 0.0
    number_of_steps: PositiveInt = 3
    trade_direction: str = "Both"
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 5
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class DoubleSupertrendMultiStepTakeProfitStrategy(Strategy):
    """Trade dual Supertrend agreement with fixed multi-step profit limits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed ``quantity`` of 1.0 BTC maps to
    ``order_fraction``). The source doubled net-position reversal is replaced by a
    reduce-only close of the old side; the new side opens from ``on_position_closed`` only
    once the account is flat with no pending opening orders. Take-profit limits are
    reduce-only and sized from the actual open strategy position when it opens. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit, exit latch, take profits sized from the actual position.
    """

    def __init__(self, config: DoubleSupertrendMultiStepTakeProfitStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.supertrend_1 = PineSupertrendState(config.atr_period_1, config.factor_1)
        self.supertrend_2 = PineSupertrendState(config.atr_period_2, config.factor_2)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _validate_config(config: DoubleSupertrendMultiStepTakeProfitStrategyConfig) -> None:
        if config.trade_direction not in {"Long", "Short", "Both"}:
            raise ValueError("Trade direction must be Long, Short, or Both")
        if not 1 <= config.number_of_steps <= 4:
            raise ValueError("Number of take-profit steps must be between 1 and 4")
        amounts = (
            config.take_profit_amount_1,
            config.take_profit_amount_2,
            config.take_profit_amount_3,
            config.take_profit_amount_4,
        )
        if any(amount < 0 or amount > 100 for amount in amounts):
            raise ValueError("Take-profit amounts must be between 0 and 100")
        if sum(amounts[: config.number_of_steps]) > 100:
            raise ValueError("Active take-profit amounts must not exceed 100")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        direction_1 = self.supertrend_1.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        direction_2 = self.supertrend_2.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position_side = self._position_side()
        in_position = position_side != "flat"
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=position_side == "long",
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            position_side = "flat"
        if self._has_inflight_orders():
            return
        action = decide_signal_action(
            direction_1,
            direction_2,
            self.config.trade_direction,
            position_side,
        )
        if action == "hold":
            return
        if action == "close":
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if action == "buy" else OrderSide.SELL
        close = bar.close.as_double()
        if position_side != "flat":
            # Reverse by closing the old side reduce-only; open only once actually flat.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_opening_orders():
            return
        self._enter(side, close)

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self._has_inflight_orders()
        )

    def _has_pending_opening_orders(self) -> bool:
        """Inflight orders or open orders that are not reduce-only (cancelling take profits are)."""
        if self._has_inflight_orders():
            return True
        return any(
            not order.is_reduce_only
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _position_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "long"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "short"
        return "flat"

    def _has_inflight_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size opening market order."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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

    def on_position_opened(self, event) -> None:
        """Place each enabled source profit target after an entry fill opens a position."""
        if not self.config.use_take_profit or self.instrument is None or self._exit_pending:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        is_long = position.is_long
        order_side = OrderSide.SELL if is_long else OrderSide.BUY
        entry_price = float(position.avg_px_open)
        # Size every take profit from the actual open position, never from entry sizing.
        initial_quantity = abs(float(position.quantity))
        percentages = (
            self.config.take_profit_percent_1,
            self.config.take_profit_percent_2,
            self.config.take_profit_percent_3,
            self.config.take_profit_percent_4,
        )
        amounts = (
            self.config.take_profit_amount_1,
            self.config.take_profit_amount_2,
            self.config.take_profit_amount_3,
            self.config.take_profit_amount_4,
        )
        for step in range(self.config.number_of_steps):
            if amounts[step] == 0:
                continue
            multiplier = 1.0 + percentages[step] / 100.0 if is_long else 1.0 - percentages[step] / 100.0
            try:
                quantity = self.instrument.make_qty(initial_quantity * amounts[step] / 100.0, round_down=True)
                price = self.instrument.make_price(entry_price * multiplier)
            except ValueError:
                self.log.warning(f"Take-profit step {step + 1} is below instrument precision")
                continue
            if quantity.as_double() <= 0.0:
                continue
            self.submit_order(
                self.order_factory.limit(
                    instrument_id=self.config.instrument_id,
                    order_side=order_side,
                    quantity=quantity,
                    price=price,
                    reduce_only=True,
                )
            )

    def on_position_closed(self, event) -> None:
        """Remove profit orders of the closed position, then open a deferred reversal."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_opening_orders():
            return
        self._enter(side, price)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.supertrend_1.reset()
        self.supertrend_2.reset()
