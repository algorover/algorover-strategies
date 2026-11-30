from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta
from typing import NamedTuple

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "turnaround-after-consolidation-strategy"


class TurnaroundAfterConsolidationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 5
    short_threshold: float = 90.0
    long_threshold: float = 90.0
    source_unused_low_threshold: float = 10.0
    partial_exits: bool = True
    profit_ticks: PositiveFloat = 150.0
    loss_ticks: PositiveFloat = 150.0
    first_profit_trigger_points: PositiveFloat = 50.0
    second_profit_trigger_points: PositiveFloat = 100.0
    loss_trigger_points: PositiveFloat = 100.0
    warmup_days: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.122292
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2


class ExitPlan(NamedTuple):
    """A virtual exit instruction represented as stop, target, and quantity."""

    stop_price: float | None
    target_price: float | None
    quantity: float


class TurnaroundAfterConsolidationStrategy(Strategy):
    """Port FMZ 431018 stochastic candle-direction entries and staged exits.

    The FMZ long condition compares stochastic to ``pmax`` (90), not ``pmin``
    (10). This implementation intentionally preserves that source behavior.
    The source time-window variables and ``p_parcial`` input never participate
    in an order condition, so they are not applied as filters here.

    Pine ``strategy.exit`` instructions become active after the signal bar. A
    virtual exit plan preserves that timing and uses instrument ticks for the
    source ``profit`` and ``loss`` distances. The later call with the same Pine
    exit ID replaces the earlier call when both short-side gates are true.

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap (replacing the fixed two-unit order); the half-size stage uses the
    position peak quantity. A reversal closes reduce-only first and opens once flat.
    ``stop_loss_pct`` (not in the source) exits from the actual average fill on completed
    bars with an exit latch, because the staged source exits can leave a full long without
    a reachable stop.
    """

    def __init__(self, config: TurnaroundAfterConsolidationStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.short_threshold <= 100.0:
            raise ValueError("short_threshold must be between 0 and 100")
        if not 0.0 <= config.long_threshold <= 100.0:
            raise ValueError("long_threshold must be between 0 and 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.stochastic_period)
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._exit_plan: ExitPlan | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
            self._signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        net_long = self.portfolio.is_net_long(trade_id)
        in_position = net_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=net_long,
        )
        if self._exit_pending or stop_hit:
            self._exit_plan = None
            if self._latch_exit(in_position):
                self._signal(bar, trade=False)
                return

        position = self._position_snapshot()
        if position is None:
            self._exit_plan = None
        elif self._exit_hit(bar, position[0]):
            self._submit_exit(position[0], min(position[1], self._exit_plan.quantity))
            self._exit_plan = None
            self._signal(bar, trade=False)
            return

        short_signal, long_signal = self._signal(bar, trade=True)
        if self._has_pending():
            return

        position = self._position_snapshot()
        if position is not None:
            self._exit_plan = self._next_exit_plan(
                is_long=position[0],
                quantity=position[1],
                peak_quantity=position[3],
                entry_price=position[2],
                close=bar.close.as_double(),
                tick_size=self.instrument.price_increment.as_double(),
            )

        is_long = position is not None and position[0]
        is_short = position is not None and not position[0]
        price = bar.close.as_double()
        side = None
        if short_signal and not is_short:
            side = OrderSide.SELL
        elif long_signal and not is_long:
            side = OrderSide.BUY
        if side is None:
            return
        if in_position:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < int(self.config.stochastic_period):
            return False, False
        highest = max(self._highs)
        lowest = min(self._lows)
        stochastic = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        if not trade:
            return False, False
        short_signal = stochastic >= self.config.short_threshold and close < bar.open.as_double()
        long_signal = stochastic <= self.config.long_threshold and close > bar.open.as_double()
        return short_signal, long_signal

    def _next_exit_plan(
        self,
        *,
        is_long: bool,
        quantity: float,
        peak_quantity: float,
        entry_price: float,
        close: float,
        tick_size: float,
    ) -> ExitPlan | None:
        profit_distance = float(self.config.profit_ticks) * tick_size
        loss_distance = float(self.config.loss_ticks) * tick_size
        # The filled entry size (position peak) replaces the source fixed two-unit size.
        full_size = quantity > peak_quantity / 2.0

        if not self.config.partial_exits:
            if is_long:
                return ExitPlan(entry_price - loss_distance, entry_price + profit_distance, quantity)
            return ExitPlan(entry_price + loss_distance, entry_price - profit_distance, quantity)

        if is_long and full_size:
            if close < entry_price - float(self.config.loss_trigger_points):
                return ExitPlan(entry_price - loss_distance, None, quantity)
            if close > entry_price + float(self.config.first_profit_trigger_points):
                return ExitPlan(None, entry_price + profit_distance, quantity / 2.0)
        elif is_long:
            if close > entry_price + float(self.config.second_profit_trigger_points):
                return ExitPlan(None, entry_price + profit_distance * 1.5, quantity)
            if close < entry_price:
                return ExitPlan(entry_price, None, quantity)
        elif full_size:
            plan = None
            if close > entry_price - float(self.config.loss_trigger_points):
                plan = ExitPlan(entry_price + loss_distance, None, quantity)
            if close < entry_price + float(self.config.first_profit_trigger_points):
                plan = ExitPlan(None, entry_price - profit_distance, quantity / 2.0)
            return plan
        else:
            plan = None
            if close > entry_price:
                plan = ExitPlan(entry_price, None, quantity)
            if close < entry_price + float(self.config.second_profit_trigger_points):
                plan = ExitPlan(None, entry_price - profit_distance * 1.5, quantity)
            return plan
        return None

    def _exit_hit(self, bar: Bar, is_long: bool) -> bool:
        plan = self._exit_plan
        if plan is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return (plan.stop_price is not None and low <= plan.stop_price) or (
                plan.target_price is not None and high >= plan.target_price
            )
        return (plan.stop_price is not None and high >= plan.stop_price) or (
            plan.target_price is not None and low <= plan.target_price
        )

    def _position_snapshot(self) -> tuple[bool, float, float, float] | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        position = positions[0]
        return (
            position.is_long,
            position.quantity.as_double(),
            float(position.avg_px_open),
            position.peak_qty.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _submit_exit(self, is_long: bool, quantity_value: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._exit_plan = None
