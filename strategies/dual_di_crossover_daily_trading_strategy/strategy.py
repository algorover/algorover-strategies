from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-di-crossover-daily-trading-strategy"
_STOP_ORDER_TYPES = (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)


class _WilderRma:
    """Pine-compatible RMA seeded with a simple average."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._seed: list[float] = []
        self.initialized = False

    def update(self, value: float) -> float | None:
        if not self.initialized:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            self.initialized = True
            return self.value
        self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._seed.clear()
        self.initialized = False


class _DualDiSignal:
    """Calculate the source DI pair and report confirmed cross direction."""

    def __init__(self, di_length: int, atr_length: int = 14) -> None:
        self._true_range = _WilderRma(atr_length)
        self._plus_dm = _WilderRma(di_length)
        self._minus_dm = _WilderRma(di_length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_plus_di: float | None = None
        self._prev_minus_di: float | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None
        self.atr: float | None = None

    def update(self, high: float, low: float, close: float) -> int:
        """Return 1 for a bullish cross, -1 for bearish, otherwise 0."""
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return 0

        assert self._prev_low is not None
        assert self._prev_close is not None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(
            high - low,
            abs(high - self._prev_close),
            abs(low - self._prev_close),
        )
        average_range = self._true_range.update(true_range)
        average_plus = self._plus_dm.update(plus_dm)
        average_minus = self._minus_dm.update(minus_dm)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        if average_range is None or average_plus is None or average_minus is None:
            return 0

        next_plus = 0.0 if average_range == 0.0 else 100.0 * average_plus / average_range
        next_minus = 0.0 if average_range == 0.0 else 100.0 * average_minus / average_range
        self._prev_plus_di = self.plus_di
        self._prev_minus_di = self.minus_di
        self.plus_di = next_plus
        self.minus_di = next_minus
        self.atr = average_range
        if self._prev_plus_di is None or self._prev_minus_di is None:
            return 0
        if self._prev_plus_di <= self._prev_minus_di and next_plus > next_minus:
            return 1
        if self._prev_plus_di >= self._prev_minus_di and next_plus < next_minus:
            return -1
        return 0

    def reset(self) -> None:
        self._true_range.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_plus_di = None
        self._prev_minus_di = None
        self.plus_di = None
        self.minus_di = None
        self.atr = None


def _bracket_prices(
    side: OrderSide,
    reference_price: float,
    atr: float,
    atr_multiplier: float,
) -> tuple[float, float]:
    """Return the source stop and take-profit prices as a pair."""
    distance = atr_multiplier * atr
    if side == OrderSide.BUY:
        return reference_price - distance, reference_price + 2.0 * distance
    return reference_price + distance, reference_price - 2.0 * distance


class DualDiCrossoverDailyTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_multiplier: PositiveFloat = 1.0
    di_length: PositiveInt = 14
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class DualDiCrossoverDailyTradingStrategy(Strategy):
    """Trade both DI cross directions with a one-ATR stop and two-ATR target.

    Each entry is a bracket: sized market entry plus reduce-only ATR stop-loss and
    2x take-profit (the source loss exit, kept unchanged). Opening orders go only
    through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. An opposite cross cancels the open bracket legs and closes the
    position reduce-only first; the new bracket is deferred to ``on_position_closed``
    and opens only once flat with no pending orders.

    Restart protection: every live bar, a net position without an open (or in-flight)
    reduce-only stop gets its stop and target re-submitted from the cached position's
    ``avg_px_open`` with ``atr_multiplier`` x current ATR; without ATR, a single strategy
    position record, or when that stop is already crossed, the position is closed
    through a reduce-only exit latch that blocks entries until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing and close-then-open
    reversal. 2026-09-26: restart stop re-creation and exit latch.
    """

    def __init__(self, config: DualDiCrossoverDailyTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _DualDiSignal(int(config.di_length))
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        direction = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._restart_guard(bar.close.as_double()):
            return
        if direction == 0 or self._signal.atr is None:
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if direction > 0 and is_long:
            return
        if direction < 0 and is_short:
            return
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double(), self._signal.atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter_bracket(side, bar.close.as_double(), self._signal.atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        if self._exit_pending:
            self._deferred_entry = None
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if not self._is_flat() or self._has_pending():
            return
        self._enter_bracket(side, price, atr)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _restart_guard(self, close: float) -> bool:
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
            o.is_reduce_only and o.order_type in _STOP_ORDER_TYPES for o in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long or self._signal.atr is None:
            return self._latch_exit()
        stop, target = _bracket_prices(
            OrderSide.BUY if is_long else OrderSide.SELL,
            entry,
            self._signal.atr,
            float(self.config.atr_multiplier),
        )
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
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
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> int:
        return self._signal.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _enter_bracket(self, side: OrderSide, reference_price: float, atr: float) -> None:
        stop_price, take_price = _bracket_prices(
            side,
            reference_price,
            atr,
            float(self.config.atr_multiplier),
        )
        if stop_price <= 0.0 or take_price <= 0.0:
            return
        quantity = self._quantity(reference_price)
        if quantity is None:
            return
        orders = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=self.instrument.make_price(stop_price),
            tp_price=self.instrument.make_price(take_price),
            tp_post_only=False,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._deferred_entry = None
        self._exit_pending = False
        self._signal.reset()
