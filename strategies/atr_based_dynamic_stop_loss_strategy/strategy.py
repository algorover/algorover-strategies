from __future__ import annotations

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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


@dataclass(frozen=True)
class SignalState:
    """Hold recursive EMA and Wilder ATR values for one closed bar."""

    fast_ema: float
    slow_ema: float
    atr: float | None
    previous_close: float
    true_ranges: tuple[float, ...]
    crossed_up: bool


@dataclass(frozen=True)
class TradeState:
    """Hold the source strategy's persistent levels for one open long trade."""

    entry_price: float
    stop_price: float
    take_profit_price: float
    atr_down: float
    atr_up: float
    atr_current: float
    atr_ref: float
    took_profit: bool


@dataclass(frozen=True)
class TradeDecision:
    """Describe the next persistent state and source-sized exit action."""

    state: TradeState | None
    exit_quantity: float
    take_partial_profit: bool


def update_signal_state(
    *,
    high: float,
    low: float,
    close: float,
    fast_period: int,
    slow_period: int,
    atr_period: int,
    previous: SignalState | None,
) -> SignalState:
    """Update Pine-compatible recursive EMAs and Wilder ATR from a closed bar."""
    if previous is None:
        fast_ema = close
        slow_ema = close
        true_range = high - low
        ranges = (true_range,)
        atr = true_range if atr_period == 1 else None
        crossed_up = False
    else:
        fast_alpha = 2.0 / (fast_period + 1.0)
        slow_alpha = 2.0 / (slow_period + 1.0)
        fast_ema = fast_alpha * close + (1.0 - fast_alpha) * previous.fast_ema
        slow_ema = slow_alpha * close + (1.0 - slow_alpha) * previous.slow_ema
        true_range = max(
            high - low,
            abs(high - previous.previous_close),
            abs(low - previous.previous_close),
        )
        if previous.atr is None:
            ranges = previous.true_ranges + (true_range,)
            if len(ranges) >= atr_period:
                ranges = ranges[-atr_period:]
                atr = sum(ranges) / atr_period
            else:
                atr = None
        else:
            ranges = previous.true_ranges
            atr = ((atr_period - 1.0) * previous.atr + true_range) / atr_period
        crossed_up = previous.fast_ema <= previous.slow_ema and fast_ema > slow_ema

    return SignalState(
        fast_ema=fast_ema,
        slow_ema=slow_ema,
        atr=atr,
        previous_close=close,
        true_ranges=ranges,
        crossed_up=crossed_up,
    )


def open_trade_state(
    *,
    midpoint: float,
    atr: float,
    stop_atr_multiple: float,
    take_profit_atr_multiple: float,
) -> TradeState:
    """Create the source levels established by a two-unit long entry."""
    return TradeState(
        entry_price=midpoint,
        stop_price=midpoint - atr * stop_atr_multiple,
        take_profit_price=midpoint + atr * take_profit_atr_multiple,
        atr_down=midpoint - atr * stop_atr_multiple,
        atr_up=midpoint + atr,
        atr_current=midpoint,
        atr_ref=atr,
        took_profit=False,
    )


def update_trade_state(
    *,
    midpoint: float,
    current_atr: float,
    state: TradeState,
    full_quantity: float,
    partial_quantity: float,
) -> TradeDecision:
    """Apply the Pine stop, stepped ATR levels, and one-unit partial profit."""
    stop_triggered = midpoint < state.stop_price or midpoint < state.atr_down
    atr_ref = state.atr_ref
    atr_down = state.atr_down
    atr_up = state.atr_up
    atr_current = state.atr_current

    if midpoint > atr_up:
        if state.took_profit:
            atr_ref = current_atr
        atr_div = int((midpoint - state.entry_price) / atr_ref)
        atr_down = state.entry_price + atr_ref * (atr_div - 1.0)
        atr_up = state.entry_price + atr_ref * (atr_div + 1.0)
        atr_current = state.entry_price + atr_ref * atr_div

    if stop_triggered:
        exit_quantity = partial_quantity if state.took_profit else full_quantity
        return TradeDecision(None, exit_quantity, False)

    take_partial = midpoint > state.take_profit_price and not state.took_profit
    next_state = TradeState(
        entry_price=state.entry_price,
        stop_price=state.stop_price,
        take_profit_price=state.take_profit_price,
        atr_down=atr_down,
        atr_up=atr_up,
        atr_current=atr_current,
        atr_ref=atr_ref,
        took_profit=state.took_profit or take_partial,
    )
    return TradeDecision(
        state=next_state,
        exit_quantity=partial_quantity if take_partial else 0.0,
        take_partial_profit=take_partial,
    )


class AtrBasedDynamicStopLossStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configuration for the representable defaults of FMZ strategy 428857."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 5
    slow_ema_period: PositiveInt = 20
    atr_period: PositiveInt = 14
    stop_atr_multiple: PositiveFloat = 1.5
    take_profit_atr_multiple: PositiveFloat = 3.0
    full_quantity: PositiveFloat = 2.0
    partial_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 20


class AtrBasedDynamicStopLossStrategy(Strategy):
    """Trade the source's long-only daily EMA crossover and stepped ATR exit."""

    def __init__(self, config: AtrBasedDynamicStopLossStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if float(config.partial_quantity) > float(config.full_quantity):
            raise ValueError("partial_quantity must be <= full_quantity")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal_state: SignalState | None = None
        self._trade_state: TradeState | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        if signal.atr is None:
            return

        midpoint = (bar.low.as_double() + bar.high.as_double()) / 2.0
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions and self._trade_state is not None:
            decision = update_trade_state(
                midpoint=midpoint,
                current_atr=signal.atr,
                state=self._trade_state,
                full_quantity=float(self.config.full_quantity),
                partial_quantity=float(self.config.partial_quantity),
            )
            self._trade_state = decision.state
            if decision.exit_quantity > 0.0 and not self._has_pending_orders():
                actual = self._open_quantity()
                if actual <= 0.0:
                    return
                if decision.take_partial_profit:
                    exit_quantity = actual * (
                        float(self.config.partial_quantity) / float(self.config.full_quantity)
                    )
                else:
                    exit_quantity = actual
                self._submit_exit(exit_quantity)
            return

        if not positions and self._trade_state is not None and not self._has_pending_orders():
            self._trade_state = None
        if positions or self._has_pending_orders() or not signal.crossed_up:
            return

        self._trade_state = open_trade_state(
            midpoint=midpoint,
            atr=signal.atr,
            stop_atr_multiple=float(self.config.stop_atr_multiple),
            take_profit_atr_multiple=float(self.config.take_profit_atr_multiple),
        )
        self._submit_entry(midpoint)

    def _update_signal(self, bar: Bar) -> SignalState:
        """Update the source indicators and crossover state."""
        self._signal_state = update_signal_state(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            fast_period=int(self.config.fast_ema_period),
            slow_period=int(self.config.slow_ema_period),
            atr_period=int(self.config.atr_period),
            previous=self._signal_state,
        )
        return self._signal_state

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_exit(self, raw_quantity: float) -> None:
        """Submit a reduce-only exit sized from the actual open position."""
        assert self.instrument is not None
        if raw_quantity <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _submit_entry(self, price: float) -> None:
        """Submit one managed long entry after V3 exposure and minimum checks."""
        quantity = self._qty(price)
        if quantity is None:
            self._trade_state = None
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-based-dynamic-stop-loss-strategy",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-based-dynamic-stop-loss-strategy",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
                "leverage": decision.leverage,
            },
        )
        return quantity

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal_state = None
        self._trade_state = None
