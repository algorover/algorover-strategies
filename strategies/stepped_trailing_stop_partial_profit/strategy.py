from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def advance_profit_stage(
    stage: int,
    high_points: float,
    tp1_points: int,
    tp2_points: int,
) -> int:
    """Return the next Pine-compatible stage, advancing at most once per bar."""
    if stage == 1 and high_points >= tp1_points:
        return 2
    if stage == 2 and high_points >= tp2_points:
        return 3
    return stage


def long_exit_reason(
    open_price: float,
    high_price: float,
    low_price: float,
    stop_price: float,
    target_price: float,
) -> str | None:
    """Return ``stop`` or ``target`` using TradingView's assumed OHLC path."""
    stop_touched = low_price <= stop_price
    target_touched = high_price >= target_price
    if stop_touched and target_touched:
        high_first = abs(open_price - high_price) < abs(open_price - low_price)
        return "target" if high_first else "stop"
    if stop_touched:
        return "stop"
    if target_touched:
        return "target"
    return None


STRATEGY_SLUG = "stepped-trailing-stop-partial-profit"


class SteppedTrailingStopPartialProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sl_points: PositiveInt = 100
    tp1_points: PositiveInt = 100
    tp2_points: PositiveInt = 200
    tp3_points: PositiveInt = 300
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class SteppedTrailingStopPartialProfit(Strategy):
    """Long SMA crossover with the FMZ stepped stop and final profit target.

    FMZ 433572 enters long when SMA(14) crosses above SMA(28). The active stop
    starts 100 ticks below entry, moves to entry after a 100-tick favorable
    excursion, and moves to the first target after a 200-tick excursion. The
    complete position exits at 300 ticks. Stage changes apply from the next bar,
    matching Pine's bar-close order modification semantics.

    Strategy Refactor V3 (2026-09-26): the fixed one-unit order (1 SOL) maps to the
    managed capital fraction (median SOLUSDT daily close 75.065 over the benchmark
    window) and every opening order goes through the shared decision with the Runtime
    exposure snapshot. After a restart without entry state the stop is rebuilt from the
    actual average fill at stage 1 (initial stop); a net position without a strategy
    position record is closed. Every exit latches cancel + reduce-only close until flat
    with nothing pending.
    """

    def __init__(self, config: SteppedTrailingStopPartialProfitConfig) -> None:
        super().__init__(config)
        if not config.tp1_points < config.tp2_points < config.tp3_points:
            raise ValueError("profit targets must be strictly increasing")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(14)
        self._slow = SimpleMovingAverage(28)
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price: float | None = None
        self._stage = 0
        self._exit_requested = False
        self._exit_pending = False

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
            self._update_crossover(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        crossed_up = self._update_crossover(bar.close.as_double())
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False

        if not in_position:
            self._reset_position_state()
            if crossed_up and not self._has_pending():
                self._submit_entry(bar.close.as_double())
            return

        if self._has_pending():
            return
        if not is_long or (self._entry_price is None and not self._restore_entry()):
            # Unexpected short or a net position without a strategy position record.
            self._exit_requested = True
            self._latch_exit(True)
            return

        tick_size = self.instrument.price_increment.as_double()
        stop_points = self._stop_offset_points()
        stop_price = self._entry_price + stop_points * tick_size
        target_price = self._entry_price + int(self.config.tp3_points) * tick_size
        reason = long_exit_reason(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            stop_price,
            target_price,
        )
        if reason is not None:
            self._exit_requested = True
            self._latch_exit(True)
            return

        favorable_points = (bar.high.as_double() - self._entry_price) / tick_size
        self._stage = advance_profit_stage(
            self._stage,
            favorable_points,
            int(self.config.tp1_points),
            int(self.config.tp2_points),
        )

    def on_order_filled(self, event) -> None:
        if event.order_side == OrderSide.BUY and self._entry_price is None:
            self._entry_price = event.last_px.as_double()
            self._stage = 1
            self._exit_requested = False

    def _update_crossover(self, close: float) -> bool:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        crossed_up = False
        if (
            self._fast.initialized
            and self._slow.initialized
            and self._previous_fast is not None
            and self._previous_slow is not None
        ):
            crossed_up = (
                self._previous_fast <= self._previous_slow
                and float(self._fast.value) > float(self._slow.value)
            )
        if self._fast.initialized and self._slow.initialized:
            self._previous_fast = float(self._fast.value)
            self._previous_slow = float(self._slow.value)
        return crossed_up

    def _stop_offset_points(self) -> int:
        if self._stage == 2:
            return 0
        if self._stage >= 3:
            return int(self.config.tp1_points)
        return -int(self.config.sl_points)

    def _restore_entry(self) -> bool:
        """Rebuild the stepped stop from the actual average fill at stage 1."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._stage = 1
        self._exit_requested = False
        return True

    def _submit_entry(self, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _reset_position_state(self) -> None:
        self._entry_price = None
        self._stage = 0
        self._exit_requested = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._reset_position_state()
        self._exit_pending = False
