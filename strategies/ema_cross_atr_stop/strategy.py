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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-atr-stop"


class EmaCrossAtrStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 21
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.018606
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0224


class EmaCrossAtrStop(Strategy):
    """Trade EMA crossovers in both directions with a refreshed ATR stop.

    The source strategy runs on daily bars. Opposite crossover entries reverse
    the position. While a position is open, its stop is recalculated on each
    bar from the actual average entry price and the current ATR value.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed 1-unit ``trade_size``). An opposite
    crossover closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The stop is
    derived from ``avg_px_open`` on every bar, so it is rebuilt after a restart; a
    position without a position record, or while ATR is unavailable, is closed. Stop
    exits latch (cancel open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit latch.
    """

    def __init__(self, config: EmaCrossAtrStopConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_multiplier < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._stop_price: float | None = None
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
            self._advance(data, generate_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # The stop uses the ATR known before this bar, as in the source.
        self._refresh_stop(is_long=is_long, in_position=in_position)
        stop_hit = in_position and self._stop_was_hit(bar, is_long=is_long)

        signal = self._advance(bar, generate_signal=True)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return

        close = bar.close.as_double()
        side = None
        if signal > 0 and not is_long:
            side = OrderSide.BUY
        elif signal < 0 and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, generate_signal: bool) -> int:
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._atr.handle_bar(bar)

        signal = 0
        if self._fast_ema.initialized and self._slow_ema.initialized:
            fast = float(self._fast_ema.value)
            slow = float(self._slow_ema.value)
            if generate_signal:
                signal = self.cross_signal(previous_fast, previous_slow, fast, slow)
            self._previous_fast = fast
            self._previous_slow = slow
        return signal

    @staticmethod
    def cross_signal(
        previous_fast: float | None,
        previous_slow: float | None,
        fast: float,
        slow: float,
    ) -> int:
        """Return 1 for an upward cross, -1 for a downward cross, or 0."""
        if previous_fast is None or previous_slow is None:
            return 0
        if previous_fast <= previous_slow and fast > slow:
            return 1
        if previous_fast >= previous_slow and fast < slow:
            return -1
        return 0

    @staticmethod
    def stop_price(entry_price: float, atr: float, multiplier: float, *, is_long: bool) -> float:
        """Calculate the source stop formula for the current position side."""
        offset = atr * multiplier
        return entry_price - offset if is_long else entry_price + offset

    def _refresh_stop(self, *, is_long: bool, in_position: bool) -> None:
        """Rebuild the stop from the actual average entry price and current ATR."""
        self._stop_price = None
        if not in_position or not self._atr.initialized:
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return
        self._stop_price = self.stop_price(
            float(positions[0].avg_px_open),
            float(self._atr.value),
            float(self.config.atr_multiplier),
            is_long=is_long,
        )

    def _stop_was_hit(self, bar: Bar, *, is_long: bool) -> bool:
        if self._stop_price is None:
            # No position record or no ATR yet: exit rather than hold unprotected.
            return True
        if is_long:
            return bar.low.as_double() <= self._stop_price
        return bar.high.as_double() >= self._stop_price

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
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
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._stop_price = None
        self._exit_pending = False
        self._deferred_entry = None
