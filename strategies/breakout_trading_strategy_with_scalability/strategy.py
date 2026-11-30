from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    OrderSizingErrorCode,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class BreakoutSignal:
    """Describe the crossover direction and active swing levels for one bar."""

    side: OrderSide | None
    swing_high: float | None
    swing_low: float | None


def exit_target(close: float, side: OrderSide, percent: float) -> float:
    """Return the FMZ limit target recalculated from the current close."""
    multiplier = 1.0 + percent / 100.0 if side == OrderSide.BUY else 1.0 - percent / 100.0
    return close * multiplier


class SwingBreakoutEngine:
    """Confirm delayed swing points and reproduce Pine crossover semantics."""

    def __init__(self, lookback: int) -> None:
        if lookback < 3:
            raise ValueError("Swing lookback must be at least 3")
        self.lookback = lookback
        self.highs: deque[float] = deque(maxlen=lookback + 1)
        self.lows: deque[float] = deque(maxlen=lookback + 1)
        self.swing_high: float | None = None
        self.swing_low: float | None = None
        self.previous_close: float | None = None
        self.previous_swing_high: float | None = None
        self.previous_swing_low: float | None = None

    def update(self, high: float, low: float, close: float) -> BreakoutSignal:
        """Update the persistent swings and return the current crossover direction."""
        self.highs.append(high)
        self.lows.append(low)

        if len(self.highs) == self.highs.maxlen:
            candidate_high = self.highs[0]
            candidate_low = self.lows[0]
            if candidate_high > max(tuple(self.highs)[1:]):
                self.swing_high = candidate_high
            if candidate_low < min(tuple(self.lows)[1:]):
                self.swing_low = candidate_low

        side: OrderSide | None = None
        if (
            self.previous_close is not None
            and self.previous_swing_high is not None
            and self.swing_high is not None
            and close > self.swing_high
            and self.previous_close <= self.previous_swing_high
        ):
            side = OrderSide.BUY
        elif (
            self.previous_close is not None
            and self.previous_swing_low is not None
            and self.swing_low is not None
            and close < self.swing_low
            and self.previous_close >= self.previous_swing_low
        ):
            side = OrderSide.SELL

        self.previous_close = close
        self.previous_swing_high = self.swing_high
        self.previous_swing_low = self.swing_low
        return BreakoutSignal(side, self.swing_high, self.swing_low)

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.swing_high = None
        self.swing_low = None
        self.previous_close = None
        self.previous_swing_high = None
        self.previous_swing_low = None


class BreakoutTradingStrategyWithScalabilityConfig(ManagedStrategyConfig, frozen=True):
    """Configuration preserving the representable numeric FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    swing_lookback: PositiveInt = 20
    stop_target_percent: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 12.0
    warmup_days: PositiveInt = 1


class BreakoutTradingStrategyWithScalability(Strategy):
    """Migrate the executable one-hour bar behavior of FMZ strategy 430598."""

    def __init__(self, config: BreakoutTradingStrategyWithScalabilityConfig) -> None:
        super().__init__(config)
        if config.swing_lookback < 3:
            raise ValueError("Swing lookback must be at least 3")
        if config.stop_target_percent >= 100.0:
            raise ValueError("Stop target percent must be less than 100")
        self.instrument: Instrument | None = None
        self.signals = SwingBreakoutEngine(config.swing_lookback)
        self.pending_exit_target: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_signals(bar)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        position = positions[0] if positions else None
        close = bar.close.as_double()

        if self._loss_exit_hit(close, position):
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.pending_exit_target = None
            return

        if self._has_pending_orders():
            return

        if signal.side is not None and not self._position_matches(position, signal.side):
            self.cancel_all_orders(self.config.instrument_id)
            self._submit_entry(signal.side, close, position)
            return

        if position is not None:
            self.cancel_all_orders(self.config.instrument_id)
            side = OrderSide.BUY if position.is_long else OrderSide.SELL
            self._submit_exit(side, exit_target(close, side, self.config.stop_target_percent))

    def _update_signals(self, bar: Bar) -> BreakoutSignal:
        return self.signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    @staticmethod
    def _position_matches(position, side: OrderSide) -> bool:
        if position is None:
            return False
        return position.is_long if side == OrderSide.BUY else position.is_short

    def _submit_entry(self, side: OrderSide, close: float, position) -> None:
        assert self.instrument is not None
        close_quantity = position.quantity.as_double() if position is not None else 0.0
        quantity = self._qty(close, close_quantity=close_quantity)
        if quantity is None:
            return
        self.pending_exit_target = exit_target(close, side, self.config.stop_target_percent)
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, close_quantity: float = 0.0):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            submitted_notional = decision.target_notional + max(close_quantity, 0.0) * price * multiplier
            if gross + reserved + submitted_notional > decision.maximum_notional:
                raise OrderSizingError(
                    OrderSizingErrorCode.EXPOSURE_LIMIT_EXCEEDED,
                    "netting reversal exceeds the managed exposure cap",
                    context={
                        "current_gross_exposure": gross,
                        "reserved_open_order_exposure": reserved,
                        "submitted_notional": submitted_notional,
                        "maximum_notional": decision.maximum_notional,
                    },
                )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + max(close_quantity, 0.0),
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="breakout-trading-strategy-with-scalability",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="breakout-trading-strategy-with-scalability",
            instrument_id=str(self.config.instrument_id),
            context={
                "current_equity": equity,
                "current_gross_exposure": gross,
                "reserved_open_order_exposure": reserved,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, close: float, position) -> bool:
        if position is None:
            return False
        entry_price = float(position.avg_px_open)
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (
            position.is_long and close <= entry_price * (1.0 - stop_fraction)
        ) or (
            position.is_short and close >= entry_price * (1.0 + stop_fraction)
        )

    def on_order_filled(self, event) -> None:
        if self.pending_exit_target is None:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        side = OrderSide.BUY if position.is_long else OrderSide.SELL
        target = self.pending_exit_target
        self.pending_exit_target = None
        self._submit_exit(side, target)

    def _submit_exit(self, position_side: OrderSide, target: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        exit_side = OrderSide.SELL if position_side == OrderSide.BUY else OrderSide.BUY
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=position.quantity,
            price=self.instrument.make_price(target),
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self.pending_exit_target = None
