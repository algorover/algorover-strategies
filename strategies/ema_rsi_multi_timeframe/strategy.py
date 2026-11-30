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
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PositionSide = Literal[-1, 0, 1]


class WilderAverage:
    """Pine-compatible Wilder average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceRsi:
    """Calculate Pine RSI from Wilder-smoothed gains and losses."""

    def __init__(self, period: int) -> None:
        self._gains = WilderAverage(period)
        self._losses = WilderAverage(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        gain = self._gains.update(max(change, 0.0))
        loss = self._losses.update(max(-change, 0.0))
        if gain is not None and loss is not None:
            if loss == 0.0:
                self.value = 100.0
            elif gain == 0.0:
                self.value = 0.0
            else:
                relative_strength = gain / loss
                self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        self._previous_close = close

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous_close = None
        self.value = None


class SourceAtr:
    """Calculate Pine ATR from true range and Wilder smoothing."""

    def __init__(self, period: int) -> None:
        self._average = WilderAverage(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self.value = self._average.update(true_range)
        self._previous_close = close

    def reset(self) -> None:
        self._average.reset()
        self._previous_close = None
        self.value = None


def crossover_direction(
    previous_short: float,
    previous_long: float,
    short: float,
    long: float,
) -> PositionSide:
    """Return the source SMA crossover direction for the current bar."""
    if previous_short <= previous_long and short > long:
        return 1
    if previous_short >= previous_long and short < long:
        return -1
    return 0


def source_entry_quantity(
    direction: PositionSide,
    rsi: float,
    large_quantity: float,
    bracket_quantity: float,
) -> float:
    """Resolve repeated same-ID Pine entries using their source execution order."""
    if direction == 1:
        if rsi > 30.0:
            return bracket_quantity
        if rsi > 20.0:
            return large_quantity
    if direction == -1:
        if rsi < 30.0:
            return bracket_quantity
        if rsi < 50.0:
            return large_quantity
    return 0.0


def source_exit_levels(
    direction: PositionSide,
    high: float,
    low: float,
    atr: float,
    long_atr_multiple: float,
    short_atr_multiple: float,
) -> tuple[float, float]:
    """Return the stop and take-profit levels attached on a crossover bar."""
    if direction == 1:
        return low - atr * long_atr_multiple, high + atr * long_atr_multiple
    if direction == -1:
        return high + atr * short_atr_multiple, low - atr * short_atr_multiple
    raise ValueError("direction must be long or short")


STRATEGY_SLUG = "ema-rsi-multi-timeframe"


class EmaRsiMultiTimeframeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable numeric defaults from FMZ 442232.

    The source's two fixed entry sizes map to managed sizing: the large entry is
    ``order_fraction`` and the RSI-bracket entry is ``small_entry_multiplier`` times it.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    short_sma_period: PositiveInt = 25
    long_sma_period: PositiveInt = 45
    rsi_period: PositiveInt = 7
    atr_period: PositiveInt = 3
    small_entry_multiplier: PositiveFloat = 0.1
    long_atr_multiple: PositiveFloat = 2.0
    short_atr_multiple: PositiveFloat = 3.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00643381
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00772


class EmaRsiMultiTimeframeStrategy(Strategy):
    """Trade source SMA crosses with RSI gating and fixed ATR exits.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (large entry = ``order_fraction``; RSI-bracket entry scaled by
    the bounded ``small_entry_multiplier``). An opposite cross cancels the exits, closes the
    position reduce-only and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending opening order. A same-side cross re-attaches the source ATR
    exits sized to the actual open position. A position without a working stop order
    (restart/external) is closed reduce-only and latched (cancel open orders, keep closing)
    until actually flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    actual-position exits and unprotected-position latch.
    """

    def __init__(self, config: EmaRsiMultiTimeframeConfig) -> None:
        super().__init__(config)
        if config.short_sma_period >= config.long_sma_period:
            raise ValueError("short_sma_period must be less than long_sma_period")
        if config.small_entry_multiplier > 1.0:
            raise ValueError("small_entry_multiplier must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.rsi = SourceRsi(config.rsi_period)
        self.atr = SourceAtr(config.atr_period)
        self._short_closes: deque[float] = deque(maxlen=config.short_sma_period)
        self._long_closes: deque[float] = deque(maxlen=config.long_sma_period)
        self._previous_short: float | None = None
        self._previous_long: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float, float, float, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        allow_orders = bar.ts_event >= self.config.trade_start_ns
        if allow_orders:
            in_position = self._current_side() != 0
            if self._exit_pending or (in_position and not self._has_protective_stop()):
                if self._latch_exit(in_position):
                    self._process_bar(bar, allow_orders=False)
                    return
        self._process_bar(bar, allow_orders=allow_orders)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.rsi.update(close)
        self.atr.update(high, low, close)
        self._short_closes.append(close)
        self._long_closes.append(close)
        if len(self._long_closes) < self.config.long_sma_period:
            return

        short_sma = sum(self._short_closes) / self.config.short_sma_period
        long_sma = sum(self._long_closes) / self.config.long_sma_period
        if (
            allow_orders
            and self._previous_short is not None
            and self._previous_long is not None
            and self.rsi.value is not None
            and self.atr.value is not None
        ):
            direction = crossover_direction(
                self._previous_short,
                self._previous_long,
                short_sma,
                long_sma,
            )
            multiplier = source_entry_quantity(
                direction,
                self.rsi.value,
                1.0,
                float(self.config.small_entry_multiplier),
            )
            if multiplier > 0.0:
                stop_price, take_price = source_exit_levels(
                    direction,
                    high,
                    low,
                    self.atr.value,
                    float(self.config.long_atr_multiple),
                    float(self.config.short_atr_multiple),
                )
                self._submit_entry_with_exits(direction, multiplier, stop_price, take_price, close)

        self._previous_short = short_sma
        self._previous_long = long_sma

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _open_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.quantity.as_double() for position in positions)

    def _submit_entry_with_exits(
        self,
        direction: PositionSide,
        multiplier: float,
        stop_price: float,
        take_price: float,
        close: float,
    ) -> None:
        """Replace source exits; close before reversing; size every opening order."""
        assert self.instrument is not None
        current_side = self._current_side()
        self.cancel_all_orders(self.config.instrument_id)
        if current_side == direction:
            # Same-side cross: no add-on; protect the actual open position.
            held = self._open_quantity()
            if held > 0.0:
                self._submit_exits(direction, held, stop_price, take_price)
            return
        if current_side != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (direction, multiplier, stop_price, take_price, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_opening_pending():
            return
        self._open(direction, multiplier, stop_price, take_price, close)

    def _open(
        self,
        direction: PositionSide,
        multiplier: float,
        stop_price: float,
        take_price: float,
        close: float,
    ) -> None:
        quantity = self._qty(close, multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction == 1 else OrderSide.SELL,
                quantity=quantity,
            )
        )
        self._submit_exits(direction, quantity.as_double(), stop_price, take_price)

    def _submit_exits(
        self,
        direction: PositionSide,
        quantity: float,
        stop_price: float,
        take_price: float,
    ) -> None:
        assert self.instrument is not None
        try:
            qty = self.instrument.make_qty(quantity, round_down=True)
            stop = self.instrument.make_price(stop_price)
            take = self.instrument.make_price(take_price)
        except ValueError:
            self.log.warning("Exit values violate instrument precision")
            return
        exit_side = OrderSide.SELL if direction == 1 else OrderSide.BUY
        self.submit_order(
            self.order_factory.stop_market(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=qty,
                trigger_price=stop,
                reduce_only=True,
            )
        )
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=qty,
                price=take,
                reduce_only=True,
            )
        )

    def _orders(self) -> list:
        return [
            *self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id),
            *self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id),
        ]

    def _has_pending(self) -> bool:
        return bool(self._orders())

    def _has_opening_pending(self) -> bool:
        return any(not order.is_reduce_only for order in self._orders())

    def _has_protective_stop(self) -> bool:
        return any(
            order.order_type == OrderType.STOP_MARKET and order.is_reduce_only
            for order in self._orders()
        )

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

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_position_closed(self, event) -> None:
        """Cancel the remaining protective sibling; then open a deferred reversal if flat."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.cancel_all_orders(self.config.instrument_id)
        deferred = self._deferred_entry
        self._deferred_entry = None
        if deferred is None or self._exit_pending:
            return
        if self._current_side() != 0 or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ) or self._has_opening_pending():
            return
        self._open(*deferred)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.atr.reset()
        self._short_closes.clear()
        self._long_closes.clear()
        self._previous_short = None
        self._previous_long = None
        self._exit_pending = False
        self._deferred_entry = None
