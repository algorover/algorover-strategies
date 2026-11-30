from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.events import PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.orders import LimitOrder
from nautilus_trader.model.orders import StopMarketOrder
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-reverse-buy-sell"


class PineEma:
    """Track a Pine-compatible EMA seeded by the first source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Return the current EMA after consuming one source value."""
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.period + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderAtr:
    """Track Pine ATR using true range and Wilder's RMA recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ATR after the initial simple-average seed is complete."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            self._seed.clear()
        else:
            self.value = ((self.period - 1.0) * self.value + true_range) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._seed.clear()


@dataclass(frozen=True)
class SignalState:
    """Represent the two mutually exclusive entry conditions for one bar."""

    long_entry: bool
    short_entry: bool


def evaluate_signals(
    *,
    open_price: float,
    close: float,
    fast_ema: float,
    slow_ema: float,
    atr: float,
) -> SignalState:
    """Return the source entry directions without crossover requirements."""
    ema_distance = abs(slow_ema - fast_ema)
    return SignalState(
        long_entry=close < open_price and fast_ema > slow_ema and ema_distance > atr,
        short_entry=close > open_price and fast_ema < slow_ema and ema_distance > atr,
    )


def protective_levels(
    *,
    average_entry: float,
    atr: float,
    atr_multiplier: float,
    is_long: bool,
) -> tuple[float, float]:
    """Return stop and take-profit prices in that order."""
    distance = atr_multiplier * atr
    if is_long:
        return average_entry - distance, average_entry + distance
    return average_entry + distance, average_entry - distance


class EmaReverseBuySellConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ EMA pullback strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    atr_multiplier: PositiveFloat = 2.0
    fast_ema_period: PositiveInt = 21
    slow_ema_period: PositiveInt = 55
    atr_period: PositiveInt = 14
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6394
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class EmaReverseBuySell(Strategy):
    """Trade pullbacks with slow-EMA limit entries and ATR protection.

    The Pine source uses persistent named limit entries and recalculates both
    protective prices on every completed bar. This port keeps one working
    slow-EMA limit intent per direction and keeps reduce-only ATR stop/target
    orders aligned with the actual average fill.

    Managed runtime contract: one netting position. Every opening limit order
    is sized by the shared capital-fraction decision against the Runtime
    exposure snapshot, only while flat with no working orders; a new signal
    price cancels and re-sizes the entry instead of modifying it. An opposite
    signal places a reduce-only limit close at the slow EMA first and opens the
    new side only after the position is flat. Same-side signals do not add to
    an open position (Pine default pyramiding). A position found without ATR
    protection (e.g. after a restart) gets its stop/target rebuilt from the
    actual average fill, or is closed reduce-only through an exit latch when no
    ATR is available.
    """

    def __init__(self, config: EmaReverseBuySellConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = PineEma(config.fast_ema_period)
        self.slow_ema = PineEma(config.slow_ema_period)
        self.atr = WilderAtr(config.atr_period)
        self._latest_atr: float | None = None
        self._entry_order: LimitOrder | None = None
        self._exit_order: LimitOrder | None = None
        self._stop_order: StopMarketOrder | None = None
        self._take_order: LimitOrder | None = None
        self._intent: tuple[OrderSide, float] | None = None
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
        state = self._update(bar)
        position = self._position()
        if not self._exit_pending and position is not None and self._latest_atr is None:
            if not self._is_open(self._stop_order):
                # Restart without ATR protection and no ATR to rebuild it: close.
                self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch(position)
            return
        if state is None:
            return

        if position is not None:
            self._sync_protection(position)

        side: OrderSide | None = None
        if state.long_entry:
            side = OrderSide.BUY
        elif state.short_entry:
            side = OrderSide.SELL
        if side is None or self.slow_ema.value is None:
            return
        self._intent = (side, float(self.slow_ema.value))
        # A new signal replaces the working entry or reversal close at the new price.
        for order in (self._entry_order, self._exit_order):
            if self._is_open(order):
                self.cancel_order(order)
        self._try_intent()

    @staticmethod
    def _is_open(order) -> bool:
        return order is not None and order.is_open

    def _signal_orders_working(self) -> bool:
        return self._is_open(self._entry_order) or self._is_open(self._exit_order)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _try_intent(self) -> None:
        """Act on the latest signal: close the opposite side first, open only when flat."""
        intent = self._intent
        if intent is None or self._exit_pending or self._signal_orders_working():
            return
        side, limit_value = intent
        position = self._position()
        if position is not None:
            same_side = (position.is_long and side == OrderSide.BUY) or (
                position.is_short and side == OrderSide.SELL
            )
            if same_side:
                self._intent = None  # no pyramiding onto an open position
                return
            assert self.instrument is not None
            self._exit_order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=position.quantity,
                price=self.instrument.make_price(limit_value),
                reduce_only=True,
                tags=["REVERSAL_EXIT"],
            )
            self.submit_order(self._exit_order)
            return
        if self._open_orders():
            return  # wait until protective siblings are canceled
        self._intent = None
        self._submit_entry(side, limit_value)

    def _submit_entry(self, side: OrderSide, limit_value: float) -> None:
        assert self.instrument is not None
        price = self.instrument.make_price(limit_value)
        quantity = self._qty(float(price))
        if quantity is None:
            return
        self._entry_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
            tags=["ENTRY"],
        )
        self.submit_order(self._entry_order)

    def _run_exit_latch(self, position: Position | None) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._intent = None
        self.cancel_all_orders(self.config.instrument_id)
        if position is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and self._position() is None and not self._open_orders():
            self._exit_pending = False

    def _update(self, bar: Bar) -> SignalState | None:
        """Update indicators and return signals once ATR warm-up is complete."""
        close = bar.close.as_double()
        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        atr = self.atr.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        self._latest_atr = atr
        if atr is None:
            return None
        return evaluate_signals(
            open_price=bar.open.as_double(),
            close=close,
            fast_ema=fast,
            slow_ema=slow,
            atr=atr,
        )

    def _position(self) -> Position | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _sync_protection(self, position: Position) -> None:
        """Keep stop and target orders aligned with the current ATR value."""
        assert self.instrument is not None
        if self._latest_atr is None:
            return
        stop_value, take_value = protective_levels(
            average_entry=position.avg_px_open,
            atr=self._latest_atr,
            atr_multiplier=float(self.config.atr_multiplier),
            is_long=position.is_long,
        )
        stop_price = self.instrument.make_price(stop_value)
        take_price = self.instrument.make_price(take_value)
        side = OrderSide.SELL if position.is_long else OrderSide.BUY
        quantity = position.quantity

        if self._stop_order is not None and self._stop_order.is_open:
            self.modify_order(
                self._stop_order,
                quantity=quantity,
                trigger_price=stop_price,
            )
        else:
            self._stop_order = self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                trigger_price=stop_price,
                reduce_only=True,
                tags=["STOP_LOSS"],
            )
            self.submit_order(self._stop_order)

        if self._take_order is not None and self._take_order.is_open:
            self.modify_order(self._take_order, quantity=quantity, price=take_price)
        else:
            self._take_order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                price=take_price,
                reduce_only=True,
                tags=["TAKE_PROFIT"],
            )
            self.submit_order(self._take_order)

    def on_order_filled(self, event: OrderFilled) -> None:
        """Cancel the protective sibling immediately after either exit fills."""
        if self._entry_order is not None and event.client_order_id == self._entry_order.client_order_id:
            if not self._entry_order.is_open:
                self._entry_order = None
            return
        if self._exit_order is not None and event.client_order_id == self._exit_order.client_order_id:
            if not self._exit_order.is_open:
                self._exit_order = None
            return
        if self._stop_order is not None and event.client_order_id == self._stop_order.client_order_id:
            if self._take_order is not None and self._take_order.is_open:
                self.cancel_order(self._take_order)
            self._stop_order = None
            self._take_order = None
            self._protective_exit()
        elif self._take_order is not None and event.client_order_id == self._take_order.client_order_id:
            if self._stop_order is not None and self._stop_order.is_open:
                self.cancel_order(self._stop_order)
            self._stop_order = None
            self._take_order = None
            self._protective_exit()

    def _protective_exit(self) -> None:
        """A stop/target fill is a risk exit: drop the pending reversal, no entry."""
        self._intent = None
        if self._is_open(self._exit_order):
            self.cancel_order(self._exit_order)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        for name in ("_entry_order", "_exit_order", "_stop_order", "_take_order"):
            order = getattr(self, name)
            if order is not None and event.client_order_id == order.client_order_id:
                setattr(self, name, None)
        self._release_exit_latch_if_flat()
        self._try_intent()

    def on_position_opened(self, event: PositionOpened) -> None:
        """Install protection as soon as an entry creates a position."""
        position = self._position()
        if position is not None:
            self._sync_protection(position)

    def on_position_closed(self, event: PositionClosed) -> None:
        """Remove protective and reversal orders; open a pending reversal once flat."""
        for order in (self._stop_order, self._take_order, self._exit_order):
            if self._is_open(order):
                self.cancel_order(order)
        self._stop_order = None
        self._take_order = None
        self._exit_order = None
        self._release_exit_latch_if_flat()
        self._try_intent()

    def _qty(self, price: float) -> Quantity | None:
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
        self._intent = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.atr.reset()
        self._latest_atr = None
        self._entry_order = None
        self._exit_order = None
        self._stop_order = None
        self._take_order = None
        self._intent = None
        self._exit_pending = False
