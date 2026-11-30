from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-fib-pivot-cross-bracket"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaFibPivotCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 20
    ema_slow: PositiveInt = 50
    fib_level: PositiveFloat = 0.236
    stop_loss_pct: PositiveFloat = 0.03
    take_profit_pct: PositiveFloat = 0.06
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaFibPivotCrossBracket(Strategy):
    """EMA crossover with Fibonacci and pivot filters plus percent brackets.

    FMZ index 3781 (Multi-Timeframe-EMA-with-Fibonacci-Retracement-and-Pivot-Points-Trading-Strategy.md).
    Long on EMA20/50 cross up when close exceeds 23.6% fib and S1 pivot; short on mirror vs R1.
    Pine ``30/60 * mintick`` absolute brackets converted to ``stop_loss_pct``/``take_profit_pct``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Brackets are fixed at the signal close when an entry is
    submitted; after a restart without recorded brackets they are rebuilt from the actual
    average entry price (``avg_px_open``), and a net position without a strategy position
    record is closed. A bracket hit cancels open orders and latches reduce-only closing
    until flat with nothing pending; no entry happens on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: EmaFibPivotCrossBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._fib_high: float | None = None
        self._fib_low: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if not self._exit_pending and self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position and self._bracket_hit(long=is_long, high=high, low=low)
        )

        signals = self._advance(bar, trade=True)
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return

        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        if not self._enter(side, close):
            return
        self._set_brackets(side, close)

    def _set_brackets(self, side: OrderSide, reference: float) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        take_pct = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            self._stop_price = reference * (1.0 - stop_pct)
            self._take_profit_price = reference * (1.0 + take_pct)
        else:
            self._stop_price = reference * (1.0 + stop_pct)
            self._take_profit_price = reference * (1.0 - take_pct)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_high is not None and high > self._prev_high:
            self._fib_high = high
        if self._prev_low is not None and low < self._prev_low:
            self._fib_low = low
        self._prev_high = high
        self._prev_low = low

        prev_fast = self._prev_ema_fast
        prev_slow = self._prev_ema_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        if not self._ema_fast.initialized or not self._ema_slow.initialized:
            return None
        ema_fast = float(self._ema_fast.value)
        ema_slow = float(self._ema_slow.value)
        pp = (high + low + close) / 3.0
        r1 = 2.0 * pp - low
        s1 = 2.0 * pp - high
        fib23 = None
        if self._fib_high is not None and self._fib_low is not None:
            span = self._fib_high - self._fib_low
            fib23 = self._fib_low + span * float(self.config.fib_level)

        long_sig = short_sig = False
        if trade and fib23 is not None and prev_fast is not None and prev_slow is not None:
            long_sig = (
                _crossed_over(prev_fast, prev_slow, ema_fast, ema_slow)
                and close > fib23
                and close > s1
            )
            short_sig = (
                _crossed_under(prev_fast, prev_slow, ema_fast, ema_slow)
                and close < fib23
                and close < r1
            )
        self._prev_ema_fast = ema_fast
        self._prev_ema_slow = ema_slow
        if not trade or fib23 is None:
            return None
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart or lost state: rebuild from the actual average entry price.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._set_brackets(OrderSide.BUY if long else OrderSide.SELL, entry)
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._fib_high = None
        self._fib_low = None
        self._prev_high = None
        self._prev_low = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
