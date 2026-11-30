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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class SourceDecision:
    """Return the source signal and pending-order cancellation decisions."""

    go_long: bool = False
    go_short: bool = False
    cancel_long: bool = False
    cancel_short: bool = False


class SourceState:
    """Reproduce Pine stochastic, confirmed pivots, and crossing state bar by bar."""

    def __init__(self, stoch_period: int, smooth_k: int, period_d: int) -> None:
        if min(stoch_period, smooth_k, period_d) <= 0:
            raise ValueError("indicator periods must be positive")
        self.stoch_period = stoch_period
        self.smooth_k = smooth_k
        self.period_d = period_d
        self._highs: deque[float] = deque(maxlen=stoch_period)
        self._lows: deque[float] = deque(maxlen=stoch_period)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=period_d)
        self._pivot_bars: deque[tuple[float, float]] = deque(maxlen=3)
        self._latest_pivot_low: float | None = None
        self._latest_pivot_high: float | None = None
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._previous_low: float | None = None
        self._previous_high: float | None = None
        self._previous_stop_long: float | None = None
        self._previous_stop_short: float | None = None
        self.stop_long: float | None = None
        self.stop_short: float | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        previous_position: int = 0,
        current_position: int = 0,
    ) -> SourceDecision:
        """Consume one closed bar and return all source decisions for that bar."""
        if self.stop_long is None and self._previous_low is None:
            self.stop_long = low
            self.stop_short = high

        self._pivot_bars.append((high, low))
        if len(self._pivot_bars) == 3:
            left, center, right = self._pivot_bars
            if center[0] > left[0] and center[0] > right[0]:
                self._latest_pivot_high = center[0]
            if center[1] < left[1] and center[1] < right[1]:
                self._latest_pivot_low = center[1]

        self._highs.append(high)
        self._lows.append(low)
        k: float | None = None
        d: float | None = None
        if len(self._highs) == self.stoch_period:
            lowest = min(self._lows)
            spread = max(self._highs) - lowest
            raw_k = 0.0 if spread == 0.0 else 100.0 * (close - lowest) / spread
            self._raw_k.append(raw_k)
            if len(self._raw_k) == self.smooth_k:
                k = sum(self._raw_k) / self.smooth_k
                self._k_values.append(k)
                if len(self._k_values) == self.period_d:
                    d = sum(self._k_values) / self.period_d

        go_long = bool(
            k is not None
            and d is not None
            and self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k <= self._previous_d
            and k > d
            and k < 80.0
        )
        go_short = bool(
            k is not None
            and d is not None
            and self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k >= self._previous_d
            and k < d
            and k > 20.0
        )

        if go_long:
            self.stop_long = (
                min(low, self._latest_pivot_low)
                if self._latest_pivot_low is not None
                else None
            )
        if go_short:
            self.stop_short = (
                max(high, self._latest_pivot_high)
                if self._latest_pivot_high is not None
                else None
            )

        cancel_long = bool(
            self.stop_long is not None
            and self._previous_low is not None
            and self._previous_stop_long is not None
            and self._previous_low >= self._previous_stop_long
            and low < self.stop_long
            and previous_position <= 0
            and current_position <= 0
        )
        cancel_short = bool(
            self.stop_short is not None
            and self._previous_high is not None
            and self._previous_stop_short is not None
            and self._previous_high <= self._previous_stop_short
            and high > self.stop_short
            and previous_position >= 0
            and current_position >= 0
        )

        if k is not None and d is not None:
            self._previous_k = k
            self._previous_d = d
        self._previous_low = low
        self._previous_high = high
        self._previous_stop_long = self.stop_long
        self._previous_stop_short = self.stop_short
        return SourceDecision(go_long, go_short, cancel_long, cancel_short)

    def reset(self) -> None:
        self.__init__(self.stoch_period, self.smooth_k, self.period_d)


def entry_trigger_price(close: float, tick_size: float, distance_ticks: float, side: int) -> float:
    """Return the Pine stop-entry trigger price for side 1 or -1."""
    if side not in (-1, 1):
        raise ValueError("side must be -1 or 1")
    return close + side * distance_ticks * tick_size


def exit_prices(fill_price: float, tick_size: float, take_profit_ticks: float, stop: float, side: int) -> tuple[float, float]:
    """Return stop-loss then take-profit price using Pine profit ticks."""
    if side not in (-1, 1):
        raise ValueError("side must be -1 or 1")
    return stop, fill_price + side * take_profit_ticks * tick_size


class AlertStrategyAlertsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 380402."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_ticks: PositiveFloat = 400.0
    entry_distance_ticks: PositiveFloat = 10.0
    stoch_period: PositiveInt = 13
    period_d: PositiveInt = 3
    smooth_k: PositiveInt = 4
    initial_capital: PositiveFloat = 1000.0
    order_fraction: PositiveFloat = 0.10
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 4
    trade_start_ns: PositiveInt = 1


class AlertStrategyAlerts(Strategy):
    """Four-hour stochastic stop-entry strategy with pivot stops and tick profit targets."""

    def __init__(self, config: AlertStrategyAlertsConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.source = SourceState(config.stoch_period, config.smooth_k, config.period_d)
        self._previous_position = 0
        self._entry_orders: dict[int, object] = {}
        self._entry_sides: dict[str, int] = {}
        self._exit_orders: dict[str, object] = {}

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        current_position = self._current_position()
        decision = self.source.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            previous_position=self._previous_position,
            current_position=current_position,
        )
        self._previous_position = current_position
        if not allow_orders:
            return
        if decision.cancel_long:
            self._cancel_entry(1)
        if decision.cancel_short:
            self._cancel_entry(-1)
        if decision.go_long:
            self._submit_entry(1, bar.close.as_double())
        if decision.go_short:
            self._submit_entry(-1, bar.close.as_double())

    def _current_position(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _cancel_entry(self, side: int) -> None:
        order = self._entry_orders.pop(side, None)
        if order is not None:
            self.cancel_order(order)

    def _submit_entry(self, side: int, close: float) -> None:
        """Replace the same-side pending entry at the source bar-close trigger."""
        assert self.instrument is not None
        self._cancel_entry(side)
        tick_size = self.instrument.price_increment.as_double()
        trigger = entry_trigger_price(close, tick_size, self.config.entry_distance_ticks, side)
        current_position = self._current_position()
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=close, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), strategy_size_multiplier=2.0 if current_position == -side else 1.0)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=close, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="alert-alertcondition-strategy-alerts", error=exc, instrument_id=str(self.config.instrument_id))
            return
        try:
            trigger_price = self.instrument.make_price(trigger)
        except ValueError:
            self.log.warning("Entry trigger violates instrument precision")
            return
        emit_order_sizing_approved(strategy_slug="alert-alertcondition-strategy-alerts", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == 1 else OrderSide.SELL,
            quantity=quantity,
            trigger_price=trigger_price,
        )
        self._entry_orders[side] = order
        self._entry_sides[str(order.client_order_id)] = side
        self.submit_order(order)

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def on_order_filled(self, event) -> None:
        client_order_id = str(event.client_order_id)
        side = self._entry_sides.pop(client_order_id, None)
        if side is not None:
            self._entry_orders.pop(side, None)
            self._submit_exits(side, event.last_px.as_double(), event.last_qty.as_double())
            return
        sibling_ids = [order_id for order_id in self._exit_orders if order_id != client_order_id]
        if client_order_id in self._exit_orders:
            self._exit_orders.pop(client_order_id, None)
            for order_id in sibling_ids:
                order = self._exit_orders.pop(order_id, None)
                if order is not None:
                    self.cancel_order(order)

    def _submit_exits(self, side: int, fill_price: float, fill_quantity: float) -> None:
        """Submit reduce-only stop and profit orders after a source entry fills."""
        assert self.instrument is not None
        stop = self.source.stop_long if side == 1 else self.source.stop_short
        if stop is None:
            return
        tick_size = self.instrument.price_increment.as_double()
        stop_value, take_value = exit_prices(
            fill_price,
            tick_size,
            self.config.take_profit_ticks,
            stop,
            side,
        )
        try:
            quantity = self.instrument.make_qty(fill_quantity, round_down=True)
            stop_price = self.instrument.make_price(stop_value)
            take_price = self.instrument.make_price(take_value)
        except ValueError:
            self.log.warning("Exit parameters violate instrument precision")
            return
        exit_side = OrderSide.SELL if side == 1 else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        take_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=take_price,
            reduce_only=True,
        )
        self._exit_orders[str(stop_order.client_order_id)] = stop_order
        self._exit_orders[str(take_order.client_order_id)] = take_order
        self.submit_order(stop_order)
        self.submit_order(take_order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.source.reset()
        self._previous_position = 0
        self._entry_orders.clear()
        self._entry_sides.clear()
        self._exit_orders.clear()
