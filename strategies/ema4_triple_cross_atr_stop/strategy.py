from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema4-triple-cross-atr-stop"


class Ema4TripleCrossAtrStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 4
    ema_mid: PositiveInt = 9
    ema_slow: PositiveInt = 18
    atr_length: PositiveInt = 14
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class Ema4TripleCrossAtrStop(Strategy):
    """Triple EMA cross with ATR buffer entries and EMA4 trailing stop.

    FMZ index 3847 (Multi-EMA-Cross-with-Oscillator-and-Dynamic-Support-Resistance-Trading-Strategy.md).
    Long when EMA4 crosses above EMA9 and EMA18 same bar and ``close > ema9 + atr``; short on
    inverse cross with ``close < ema9 - atr``; ``strategy.exit`` stop fixed at entry-bar EMA4
    (Pine sets stop only on the entry bar, not a trailing EMA4). Daily pivot levels are
    plot-only in Pine and omitted. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The entry-bar EMA4 stop is recorded only when the opening
    order is submitted. An opposite signal closes the open position reduce-only first and
    defers the new entry (with its EMA4 stop) until ``on_position_closed`` proves the
    account flat with no pending orders. A stop breach, or a position without a recorded
    stop, cancels open orders and closes reduce-only through a persistent latch until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    unprotected-position exit and exit latch.
    """

    def __init__(self, config: Ema4TripleCrossAtrStopConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema4 = ExponentialMovingAverage(int(config.ema_fast))
        self._ema9 = ExponentialMovingAverage(int(config.ema_mid))
        self._ema18 = ExponentialMovingAverage(int(config.ema_slow))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_ema4: float | None = None
        self._prev_ema9: float | None = None
        self._prev_ema18: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        if self._has_pending():
            if self._exit_pending:
                self._latch_exit(self._in_position())
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high_px = bar.high.as_double()
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and (
            self._stop_price <= 0.0
            or (is_long and low <= self._stop_price)
            or (is_short and high_px >= self._stop_price)
        )
        if self._exit_pending or stop_hit:
            # EMA4 stop breach, or a position without a recorded stop (unprotected).
            self._clear_stop()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return

        ema4, long_sig, short_sig = signals
        side: OrderSide | None = None
        if long_sig and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif short_sig and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, ema4)
            self._clear_stop()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, ema4)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        prev4 = self._prev_ema4
        prev9 = self._prev_ema9
        prev18 = self._prev_ema18

        self._ema4.update_raw(close)
        self._ema9.update_raw(close)
        self._ema18.update_raw(close)
        self._atr.handle_bar(bar)
        if not all(
            x.initialized for x in (self._ema4, self._ema9, self._ema18, self._atr)
        ):
            return None

        ema4 = float(self._ema4.value)
        ema9 = float(self._ema9.value)
        ema18 = float(self._ema18.value)
        atr = float(self._atr.value)

        long_sig = short_sig = False
        if trade and prev4 is not None and prev9 is not None and prev18 is not None:
            crossed_above = crossed_over(prev4, prev9, ema4, ema9) and crossed_over(
                prev4, prev18, ema4, ema18
            )
            crossed_below = crossed_under(prev4, prev9, ema4, ema9) and crossed_under(
                prev4, prev18, ema4, ema18
            )
            long_sig = crossed_above and close > ema9 + atr
            short_sig = crossed_below and close < ema9 - atr

        self._prev_ema4 = ema4
        self._prev_ema9 = ema9
        self._prev_ema18 = ema18
        return ema4, long_sig, short_sig

    def _clear_stop(self) -> None:
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, levels = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, levels)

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

    def _in_position(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id,
        )

    def _open(self, side: OrderSide, price: float, stop_price: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop_price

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
        self._exit_pending = False
        self._deferred_entry = None
        self._ema4.reset()
        self._ema9.reset()
        self._ema18.reset()
        self._atr.reset()
        self._prev_ema4 = None
        self._prev_ema9 = None
        self._prev_ema18 = None
        self._clear_stop()
