from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "granville-macd-trend"


def crossed_over(previous_a: float, previous_b: float, a: float, b: float) -> bool:
    """Return whether series A crossed strictly above series B."""
    return previous_a <= previous_b and a > b


class _MacdSignal:
    """Compute Pine-compatible MACD from repository-verified EMA indicators."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast_period = fast
        self._slow_period = slow
        self._signal_period = signal
        self._reset_indicators()

    def _reset_indicators(self) -> None:
        self._fast = ExponentialMovingAverage(self._fast_period)
        self._slow = ExponentialMovingAverage(self._slow_period)
        self._signal = ExponentialMovingAverage(self._signal_period)
        self.line = 0.0
        self.signal = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.signal = float(self._signal.value)

    def reset(self) -> None:
        self._reset_indicators()


class GranvilleMacdTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 20
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    take_profit_multiplier: PositiveFloat = 1.618
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class GranvilleMacdTrend(Strategy):
    """Long-only Granville reversal followed by three MACD confirmations.

    The reversal bar fixes the stop at its low and the profit distance at its
    range multiplied by 1.618. A later reversal replaces the pending setup,
    matching the sequential state assignments in the FMZ Pine source.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The reversal-bar stop is the loss exit: a completed bar
    low at or below it (or a long without recorded stop state, e.g. after a restart)
    cancels open orders and closes reduce-only through a latch that holds until flat
    with nothing pending, with no entry on that path. A take-profit close followed by a
    same-bar entry opens only after ``on_position_closed`` proves the account flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop exit latch and
    restart protection.
    """

    def __init__(self, config: GranvilleMacdTrendConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._macd = _MacdSignal(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._previous_close: float | None = None
        self._previous_ema: float | None = None
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._bar_index = -1
        self._clear_setup(clear_anchor=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        entry = self._advance(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # No recorded stop (e.g. after a restart) cannot be rebuilt from a preset distance.
        stop_hit = is_long and (self._stop_price <= 0.0 or low <= self._stop_price)
        if self._exit_pending or stop_hit:
            self._stop_price = 0.0
            self._take_profit_price = 0.0
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return

        closing = False
        if is_long and high >= self._take_profit_price:
            self._flatten()
            is_long = False
            closing = True

        if entry:
            close = bar.close.as_double()
            if not is_long:
                if closing:
                    # Open only after the take-profit close is actually filled.
                    self._deferred_entry = close
                else:
                    self._enter(close)
            self._stop_price = self._entry_stop
            self._take_profit_price = (
                close + self._entry_range * float(self.config.take_profit_multiplier)
            )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(price)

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

    def _advance(self, bar: Bar) -> bool:
        """Advance indicators and state, returning the final entry signal."""
        self._bar_index += 1
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._macd.update(close)

        reversal = False
        if self._ema.initialized and self._previous_close is not None and self._previous_ema is not None:
            reversal = crossed_over(
                self._previous_close,
                self._previous_ema,
                close,
                float(self._ema.value),
            )

        macd_cross = False
        if (
            self._macd.initialized
            and self._previous_macd is not None
            and self._previous_signal is not None
        ):
            macd_cross = crossed_over(
                self._previous_macd,
                self._previous_signal,
                self._macd.line,
                self._macd.signal,
            )

        if reversal:
            self._granville_done = True
            self._entry_stop = bar.low.as_double()
            self._entry_range = bar.high.as_double() - bar.low.as_double()
            self._macd_cross_done = False
            self._golden_cross_bar = None
            self._initial_macd_high = None
            self._breakout_done = False

        if self._granville_done and not self._macd_cross_done and macd_cross:
            self._macd_cross_done = True
            self._golden_cross_bar = self._bar_index
            self._initial_macd_high = self._macd.line

        if (
            self._macd_cross_done
            and not self._breakout_done
            and self._initial_macd_high is not None
            and self._macd.line > self._initial_macd_high
        ):
            self._breakout_done = True

        entry = bool(
            self._granville_done
            and self._macd_cross_done
            and self._breakout_done
            and self._golden_cross_bar is not None
            and self._bar_index > self._golden_cross_bar
            and macd_cross
        )

        self._previous_close = close
        self._previous_ema = float(self._ema.value) if self._ema.initialized else None
        if self._macd.initialized:
            self._previous_macd = self._macd.line
            self._previous_signal = self._macd.signal

        if entry:
            self._clear_setup(clear_anchor=False)
        return entry

    def _clear_setup(self, *, clear_anchor: bool) -> None:
        self._granville_done = False
        if clear_anchor:
            self._entry_stop = 0.0
            self._entry_range = 0.0
        self._macd_cross_done = False
        self._golden_cross_bar: int | None = None
        self._initial_macd_high: float | None = None
        self._breakout_done = False

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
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
        self._ema = ExponentialMovingAverage(int(self.config.ema_period))
        self._macd.reset()
        self._previous_close = None
        self._previous_ema = None
        self._previous_macd = None
        self._previous_signal = None
        self._bar_index = -1
        self._clear_setup(clear_anchor=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
