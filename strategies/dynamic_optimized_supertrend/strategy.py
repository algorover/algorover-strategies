from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-optimized-supertrend"

def direction_flip_signal(previous: int, current: int) -> OrderSide | None:
    """Map the Pine Supertrend direction change to its original entry side."""
    if previous > 0 and current < 0:
        return OrderSide.BUY
    if previous < 0 and current > 0:
        return OrderSide.SELL
    return None


def dynamic_exit_prices(
    *,
    close: float,
    atr: float,
    side: OrderSide,
    stop_loss_multiplier: float,
    take_profit_multiplier: float,
) -> tuple[float, float]:
    """Return ``(stop_price, limit_price)`` using the current bar close and ATR."""
    stop_distance = atr * stop_loss_multiplier
    take_profit_distance = atr * take_profit_multiplier
    if side == OrderSide.BUY:
        return close - stop_distance, close + take_profit_distance
    return close + stop_distance, close - take_profit_distance


def next_supertrend_state(
    *,
    previous_close: float,
    close: float,
    raw_lower: float,
    raw_upper: float,
    previous_lower: float,
    previous_upper: float,
    previous_supertrend: float,
) -> tuple[int, float, float, float]:
    """Return ``(direction, lower_band, upper_band, supertrend)`` for one bar."""
    lower = raw_lower
    upper = raw_upper
    if lower <= previous_lower and previous_close >= previous_lower:
        lower = previous_lower
    if upper >= previous_upper and previous_close <= previous_upper:
        upper = previous_upper

    if previous_supertrend == previous_upper:
        direction = -1 if close > upper else 1
    else:
        direction = 1 if close < lower else -1
    supertrend = lower if direction < 0 else upper
    return direction, lower, upper, supertrend


class PineSupertrend:
    """Pine v5 ``ta.supertrend`` direction state backed by Wilder ATR."""

    def __init__(self, *, atr_period: int, factor: float) -> None:
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._factor = factor
        self._previous_close: float | None = None
        self._previous_upper = 0.0
        self._previous_lower = 0.0
        self._previous_supertrend = 0.0
        self._direction = 1
        self._initialized = False

    @property
    def direction(self) -> int:
        return self._direction

    @property
    def atr_value(self) -> float:
        return float(self._atr.value)

    @property
    def ready(self) -> bool:
        return self._initialized and self._atr.initialized

    def update(self, bar: Bar) -> int | None:
        """Update the indicator and return the prior direction once a flip is evaluable."""
        self._atr.handle_bar(bar)
        if not self._atr.initialized:
            return None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        midpoint = (high + low) / 2.0
        distance = self._factor * self.atr_value
        lower = midpoint - distance
        upper = midpoint + distance

        if not self._initialized:
            self._previous_close = close
            self._previous_lower = lower
            self._previous_upper = upper
            self._previous_supertrend = upper
            self._direction = 1
            self._initialized = True
            return None

        previous_direction = self._direction
        previous_close = self._previous_close
        assert previous_close is not None
        self._direction, lower, upper, supertrend = next_supertrend_state(
            previous_close=previous_close,
            close=close,
            raw_lower=lower,
            raw_upper=upper,
            previous_lower=self._previous_lower,
            previous_upper=self._previous_upper,
            previous_supertrend=self._previous_supertrend,
        )

        self._previous_close = close
        self._previous_lower = lower
        self._previous_upper = upper
        self._previous_supertrend = supertrend
        return previous_direction

    def reset(self) -> None:
        self._atr.reset()
        self._previous_close = None
        self._previous_upper = 0.0
        self._previous_lower = 0.0
        self._previous_supertrend = 0.0
        self._direction = 1
        self._initialized = False


class DynamicOptimizedSupertrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    factor: PositiveFloat = 3.0
    stop_loss_multiplier: PositiveFloat = 1.0
    take_profit_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.18


class DynamicOptimizedSupertrend(Strategy):
    """Supertrend reversals with close-anchored dynamic ATR exits.

    FMZ 455364 uses Pine v5 ``ta.supertrend`` on one-hour bars. A direction
    change from positive to negative enters long, while the reverse enters
    short. Existing positions reverse on the opposite signal. Stop and limit
    levels are recalculated after every bar from that bar's close and ATR.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` replaces the former
    balance-based ``notional_fraction``). An opposite signal closes reduce-only
    first and defers the new entry to ``on_position_closed``, which opens only
    when flat with no pending orders. The source close-anchored ATR stop moves
    with every close and so does not bound the loss; an added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit, exit latch and shutdown close.
    """

    def __init__(self, config: DynamicOptimizedSupertrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = PineSupertrend(
            atr_period=int(config.atr_period),
            factor=float(config.factor),
        )
        self._stop_price = 0.0
        self._limit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._supertrend.update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._clear_exit()
                self._supertrend.update(bar)
                return
            is_long = is_short = False

        exit_requested = False
        if (is_long or is_short) and self._exit_hit(
            long=is_long,
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit()
            exit_requested = True

        previous_direction = self._supertrend.update(bar)
        if previous_direction is None:
            return
        signal = direction_flip_signal(previous_direction, self._supertrend.direction)

        entry_requested = False
        if signal is not None and (exit_requested or not self._has_pending()):
            if signal == OrderSide.BUY and not (is_long and not exit_requested):
                entry_requested = self._reverse_or_enter(
                    OrderSide.BUY, bar.close.as_double(),
                    in_position=is_short and not exit_requested, closing=exit_requested,
                )
                self._clear_exit()
            elif signal == OrderSide.SELL and not (is_short and not exit_requested):
                entry_requested = self._reverse_or_enter(
                    OrderSide.SELL, bar.close.as_double(),
                    in_position=is_long and not exit_requested, closing=exit_requested,
                )
                self._clear_exit()

        # Pine does not create strategy.exit orders until an entry has filled.
        if not entry_requested and not exit_requested:
            desired_side: OrderSide | None = None
            if is_long:
                desired_side = OrderSide.BUY
            elif is_short:
                desired_side = OrderSide.SELL
            if desired_side is not None:
                self._stop_price, self._limit_price = dynamic_exit_prices(
                    close=bar.close.as_double(),
                    atr=self._supertrend.atr_value,
                    side=desired_side,
                    stop_loss_multiplier=float(self.config.stop_loss_multiplier),
                    take_profit_multiplier=float(self.config.take_profit_multiplier),
                )

    def _reverse_or_enter(
        self, side: OrderSide, price: float, *, in_position: bool, closing: bool,
    ) -> bool:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if closing and (not self._is_flat() or self._has_pending()):
            # A source exit is still closing this bar: open after the close fills.
            self._deferred_entry = (side, price)
            return True
        return self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _exit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._limit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._limit_price
        return high >= self._stop_price or low <= self._limit_price

    def _clear_exit(self) -> None:
        self._stop_price = 0.0
        self._limit_price = 0.0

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
        self._supertrend.reset()
        self._clear_exit()
        self._exit_pending = False
        self._deferred_entry = None
