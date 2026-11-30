from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class ChandeMomentumBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the bar-based Chande Momentum Oscillator strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 9
    buy_line: float = -80.0
    sell_line: float = 80.0
    trade_size: PositiveFloat = 1.0
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 2


class ChandeMomentumCrossSignal:
    """Calculate close-based CMO values and emit threshold crossings."""

    def __init__(self, length: int, buy_line: float, sell_line: float) -> None:
        if length < 1:
            raise ValueError("Length must be at least one")
        if buy_line >= sell_line:
            raise ValueError("Buy line must be below sell line")
        self.length = length
        self.buy_line = buy_line
        self.sell_line = sell_line
        self._positive: deque[float] = deque(maxlen=length)
        self._negative: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self.previous_value: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> int | None:
        """Return 1 for a buy cross, -1 for a sell cross, 0 otherwise, or None while warming."""
        if self._previous_close is None:
            self._previous_close = close
            return None

        momentum = close - self._previous_close
        self._previous_close = close
        self._positive.append(momentum if momentum >= 0.0 else 0.0)
        self._negative.append(0.0 if momentum >= 0.0 else -momentum)
        if len(self._positive) < self.length:
            return None

        denominator = sum(self._positive) + sum(self._negative)
        if denominator == 0.0:
            self.previous_value = None
            self.value = None
            return 0

        current = 100.0 * (sum(self._positive) - sum(self._negative)) / denominator
        previous = self.previous_value
        self.value = current
        self.previous_value = current
        if previous is None:
            return 0
        if previous <= self.buy_line and current > self.buy_line:
            return 1
        if previous >= self.sell_line and current < self.sell_line:
            return -1
        return 0

    def reset(self) -> None:
        """Clear rolling momentum and crossing state."""
        self._positive.clear()
        self._negative.clear()
        self._previous_close = None
        self.previous_value = None
        self.value = None


class ChandeMomentumBreakoutStrategy(Strategy):
    """Reverse a fixed-size position when the close-based CMO crosses a source line."""

    def __init__(self, config: ChandeMomentumBreakoutStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal = ChandeMomentumCrossSignal(
            length=config.length,
            buy_line=config.buy_line,
            sell_line=config.sell_line,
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

        target_direction = self._update_signal(bar)
        if target_direction not in (-1, 1):
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        current_direction = self._current_direction()
        if target_direction == current_direction:
            return

        multiplier = float(self.config.trade_size) * (2.0 if current_direction != 0 else 1.0)
        side = OrderSide.BUY if target_direction == 1 else OrderSide.SELL
        self._submit_market_order(side, bar.close.as_double(), strategy_size_multiplier=multiplier)

    def _update_signal(self, bar: Bar) -> int | None:
        """Return the crossing direction produced by one completed close."""
        return self.signal.update(bar.close.as_double())

    def _current_direction(self) -> int:
        """Return the net portfolio direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_order(self, side: OrderSide, price: float, *, strategy_size_multiplier: float = 1.0) -> None:
        """Submit managed sizing for a flat entry or full reversal."""
        assert self.instrument is not None
        quantity = self._managed_quantity(price, strategy_size_multiplier=strategy_size_multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="chande-momentum-breakout", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chande-momentum-breakout", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
