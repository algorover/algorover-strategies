from __future__ import annotations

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "joker-trailing-take-profit"


class JokerTrailingTakeProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 23
    slow_ma_period: PositiveInt = 50
    long_take_profit_pct: PositiveFloat = 0.005
    short_take_profit_pct: PositiveFloat = 0.005
    enable_trailing: bool = True
    trailing_take_profit_pct: PositiveFloat = 0.0001
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class JokerTrailingTakeProfit(Strategy):
    """Trade SMA crossovers with fixed or ratcheting take-profit exits.

    The source strategy evaluates completed one-hour bars. A crossover reverses
    the position, and the signal close fixes the take-profit activation price.
    With trailing enabled, completed-bar highs ratchet the protective level and
    completed-bar lows/highs trigger the long/short exit respectively.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot; one netting position. An opposite
    crossover closes the open position reduce-only first and defers the new side
    (and its take-profit state) until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: JokerTrailingTakeProfitConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period >= config.slow_ma_period:
            raise ValueError("fast_ma_period must be less than slow_ma_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ma = SimpleMovingAverage(config.fast_ma_period)
        self.slow_ma = SimpleMovingAverage(config.slow_ma_period)
        self._previous_fast = 0.0
        self._previous_slow = 0.0
        self._take_profit_price = 0.0
        self._trailing_extreme = 0.0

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
            self._update_averages(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous_fast, previous_slow = self._update_averages(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        side = self._position_side()
        in_position = side is not None
        stop_hit = in_position and self._stop_hit(high, low, is_long=side == OrderSide.BUY)
        if self._exit_pending or stop_hit:
            self._clear_exit_state()
            if self._latch_exit(in_position):
                return
            side = None
        if not self.fast_ma.initialized or not self.slow_ma.initialized or self._has_pending():
            return

        if side is not None and self._take_profit_hit(side, high, low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_state()
            return

        crossed_up = previous_fast <= previous_slow and self.fast_ma.value > self.slow_ma.value
        crossed_down = previous_fast >= previous_slow and self.fast_ma.value < self.slow_ma.value
        if crossed_up:
            self._reverse_or_enter(OrderSide.BUY, close, side)
        elif crossed_down:
            self._reverse_or_enter(OrderSide.SELL, close, side)

    def _update_averages(self, close: float) -> tuple[float, float]:
        """Update both averages and return their values before this bar."""
        previous = (self._previous_fast, self._previous_slow)
        self.fast_ma.update_raw(close)
        self.slow_ma.update_raw(close)
        self._previous_fast = self.fast_ma.value
        self._previous_slow = self.slow_ma.value
        return previous

    def _position_side(self) -> OrderSide | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return OrderSide.BUY
        if self.portfolio.is_net_short(self.config.instrument_id):
            return OrderSide.SELL
        return None

    def _take_profit_hit(self, side: OrderSide, high: float, low: float) -> bool:
        """Advance the trailing state and report whether this bar exits."""
        if self._take_profit_price <= 0.0:
            return False
        if not self.config.enable_trailing:
            return high >= self._take_profit_price if side == OrderSide.BUY else low <= self._take_profit_price

        trailing_offset = self._take_profit_price * float(self.config.trailing_take_profit_pct)
        if side == OrderSide.BUY:
            if self._trailing_extreme <= 0.0:
                if high < self._take_profit_price:
                    return False
                self._trailing_extreme = high
            else:
                self._trailing_extreme = max(self._trailing_extreme, high)
            return low <= self._trailing_extreme - trailing_offset

        if self._trailing_extreme <= 0.0:
            if low > self._take_profit_price:
                return False
            self._trailing_extreme = low
        else:
            self._trailing_extreme = min(self._trailing_extreme, low)
        return high >= self._trailing_extreme + trailing_offset

    def _reverse_or_enter(self, requested: OrderSide, close: float, current: OrderSide | None) -> None:
        if current == requested:
            return
        if current is not None:
            # Close the opposite position first; open only once actually flat.
            self._clear_exit_state()
            self._deferred_entry = (requested, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._set_exit_state(requested, close)
        self._enter(requested, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._set_exit_state(side, price)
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
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def _set_exit_state(self, side: OrderSide, signal_close: float) -> None:
        pct = (
            float(self.config.long_take_profit_pct)
            if side == OrderSide.BUY
            else float(self.config.short_take_profit_pct)
        )
        self._take_profit_price = signal_close * (1.0 + pct if side == OrderSide.BUY else 1.0 - pct)
        self._trailing_extreme = 0.0

    def _clear_exit_state(self) -> None:
        self._take_profit_price = 0.0
        self._trailing_extreme = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            self._clear_exit_state()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.fast_ma.reset()
        self.slow_ma.reset()
        self._previous_fast = 0.0
        self._previous_slow = 0.0
        self._clear_exit_state()
