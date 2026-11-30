from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "mcginley-ema-crossunder-pct-bracket"


class McginleyEmaCrossunderPctBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1_period: PositiveInt = 21
    ma2_period: PositiveInt = 42
    mcginley_period: PositiveInt = 20
    mcginley_k: PositiveFloat = 0.6
    take_profit_pct: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class McginleyEmaCrossunderPctBracket(Strategy):
    """McGinley dynamic filter with EMA stack and MA1 pierce entries.

    FMZ index 5780 (麦金非动态均线交易策略McGinley-Moving-Average-Trading-Strategy.md).
    Long when EMA21>=EMA42, close>MDI, crossunder(low, EMA21) and close>EMA21; short mirror.
    Loss closes on MDI/EMA stack breakdown.     Pine ``profit=20`` ticks converted to 2% bracket.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    2026-08-21: bracket exit uses take-profit only (Pine has no stop in ``strategy.exit``);
    ``_stop_price=0`` must not participate in short OHLC checks.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Any entry signal while a position is open or being closed
    this bar (opposite reversal, or re-entry after a take-profit/stack exit) closes
    reduce-only first and defers the entry until ``on_position_closed`` proves the account
    flat with no pending orders. The take-profit level is armed only when an entry order
    is actually submitted. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a signal bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending. A net position without a strategy position record (e.g. after a restart) is
    closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open entries,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: McginleyEmaCrossunderPctBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma1 = ExponentialMovingAverage(int(config.ma1_period))
        self._ma2 = ExponentialMovingAverage(int(config.ma2_period))
        self._mdi: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_ma1: float | None = None
        self._entry_price = 0.0
        self._take_profit = 0.0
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
        signals = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        enter_long, enter_short, close_long, close_short = signals
        exiting = False
        if is_long and ((self._take_profit > 0.0 and high >= self._take_profit) or close_long):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            is_long = False
            exiting = True
        if is_short and ((self._take_profit > 0.0 and low <= self._take_profit) or close_short):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            is_short = False
            exiting = True
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        if exiting or is_long or is_short:
            # Close first (opposite side or this bar's exit); open only once actually flat.
            if not exiting:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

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
        self._clear_bracket()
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._ma1.update_raw(close)
        self._ma2.update_raw(close)
        if self._mdi is None:
            self._mdi = close
        elif self._mdi != 0.0:
            ratio = close / self._mdi
            denom = max(
                float(self.config.mcginley_k)
                * int(self.config.mcginley_period)
                * (ratio**4),
                1.0,
            )
            self._mdi += (close - self._mdi) / denom
        else:
            self._mdi = close

        enter_long = enter_short = close_long = close_short = False
        if self._ma1.initialized and self._ma2.initialized and self._mdi is not None:
            ma1 = float(self._ma1.value)
            ma2 = float(self._ma2.value)
            mdi = self._mdi
            prev_low = self._prev_low
            prev_high = self._prev_high
            prev_ma1 = self._prev_ma1
            low_cross = (
                prev_low is not None
                and prev_ma1 is not None
                and prev_low >= prev_ma1
                and low < ma1
            )
            high_cross = (
                prev_high is not None
                and prev_ma1 is not None
                and prev_high <= prev_ma1
                and high > ma1
            )
            enter_long = ma1 >= ma2 and close > mdi and low_cross and close > ma1
            enter_short = ma2 >= ma1 and close < mdi and high_cross and close < ma1
            close_long = close < mdi and close < ma1 and close < ma2
            close_short = close > mdi and close > ma1 and close > ma2

        self._prev_low = low
        self._prev_high = high
        if self._ma1.initialized:
            self._prev_ma1 = float(self._ma1.value)
        if not self._ma1.initialized or not self._ma2.initialized:
            return False, False, False, False
        return enter_long, enter_short, close_long, close_short

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._take_profit = 0.0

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
        tp = float(self.config.take_profit_pct)
        self._entry_price = price
        self._take_profit = price * (1.0 + tp) if side == OrderSide.BUY else price * (1.0 - tp)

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
        self._ma1.reset()
        self._ma2.reset()
        self._mdi = None
        self._prev_low = None
        self._prev_high = None
        self._prev_ma1 = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
