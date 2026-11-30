from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-lagging-breakout"


def moving_average_breakout_signal(
    previous_close: float | None,
    previous_fast_ma: float | None,
    close: float,
    fast_ma: float,
    slow_ma: float,
) -> int:
    """Return 1 for a long breakout, -1 for a short breakout, or 0."""
    if previous_close is None or previous_fast_ma is None:
        return 0
    if fast_ma > slow_ma and previous_close <= previous_fast_ma and close > fast_ma:
        return 1
    if fast_ma < slow_ma and previous_close >= previous_fast_ma and close < fast_ma:
        return -1
    return 0


class DualMovingAverageLaggingBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 14
    slow_ma_period: PositiveInt = 50
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    show_trades: bool = True
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageLaggingBreakout(Strategy):
    """Trade close/SMA breakouts in the direction of the two-SMA regime.

    The source updates its stop and profit target after every completed bar.
    Stored levels therefore protect the following bar and are then replaced
    using the latest bar, matching the source's bar-close calculation model.
    Its configurable ATR period only controls chart bands; execution uses the
    separate hard-coded 14-period ATR from the exit formulas.

    Strategy Refactor V3: the source full-balance sizing is replaced by the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A
    breakout against the open position closes it reduce-only first and opens the
    new side only from ``on_position_closed`` once flat with nothing pending. The
    source ATR stop/target exits are kept and now latch (cancel open orders, keep
    closing reduce-only) until flat with nothing pending; a net position without a
    strategy position record is closed.
    """

    def __init__(self, config: DualMovingAverageLaggingBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if float(config.atr_multiplier) < 0.1:
            raise ValueError("atr_multiplier must be at least 0.1")

        self.instrument: Instrument | None = None
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_period))
        self._atr = AverageTrueRange(14, ma_type=MovingAverageType.WILDER)
        self._previous_close: float | None = None
        self._previous_fast_ma: float | None = None
        self._long_stop: float | None = None
        self._long_target: float | None = None
        self._short_stop: float | None = None
        self._short_target: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._advance_indicators(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        # A net position without a strategy position record is closed rather than held.
        if self._exit_pending or (in_position and self._entry_reference() is None):
            self._clear_protection()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return

        if (is_long and self._long_exit_hit(bar)) or (is_short and self._short_exit_hit(bar)):
            self._clear_protection()
            self._latch_exit(in_position)
            return

        close = bar.close.as_double()
        direction = int(signal["direction"])
        if bool(self.config.show_trades) and direction == 1 and not is_long:
            self._open_or_defer(OrderSide.BUY, close, in_position=is_short)
            self._set_long_protection(bar, float(signal["atr"]))
            return
        if bool(self.config.show_trades) and direction == -1 and not is_short:
            self._open_or_defer(OrderSide.SELL, close, in_position=is_long)
            self._set_short_protection(bar, float(signal["atr"]))
            return

        if is_long:
            self._set_long_protection(bar, float(signal["atr"]))
        elif is_short:
            self._set_short_protection(bar, float(signal["atr"]))

    def _open_or_defer(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance_indicators(self, bar: Bar) -> dict[str, float | int] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._atr.update_raw(high, low, close)

        ready = self._fast_ma.initialized and self._slow_ma.initialized and self._atr.initialized
        if not ready:
            self._previous_close = close
            return None

        fast_ma = float(self._fast_ma.value)
        slow_ma = float(self._slow_ma.value)
        direction = moving_average_breakout_signal(
            self._previous_close,
            self._previous_fast_ma,
            close,
            fast_ma,
            slow_ma,
        )
        self._previous_close = close
        self._previous_fast_ma = fast_ma
        return {
            "direction": direction,
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "atr": float(self._atr.value),
        }

    def _set_long_protection(self, bar: Bar, atr: float) -> None:
        stop = bar.low.as_double() - atr * float(self.config.atr_multiplier)
        close = bar.close.as_double()
        self._long_stop = stop
        self._long_target = close + (close - stop) * 2.0
        self._short_stop = None
        self._short_target = None

    def _set_short_protection(self, bar: Bar, atr: float) -> None:
        stop = bar.high.as_double() + atr * float(self.config.atr_multiplier)
        close = bar.close.as_double()
        self._short_stop = stop
        self._short_target = close - (stop - close) * 2.0
        self._long_stop = None
        self._long_target = None

    def _long_exit_hit(self, bar: Bar) -> bool:
        low = bar.low.as_double()
        high = bar.high.as_double()
        return (self._long_stop is not None and low <= self._long_stop) or (
            self._long_target is not None and high >= self._long_target
        )

    def _short_exit_hit(self, bar: Bar) -> bool:
        low = bar.low.as_double()
        high = bar.high.as_double()
        return (self._short_stop is not None and high >= self._short_stop) or (
            self._short_target is not None and low <= self._short_target
        )

    def _clear_protection(self) -> None:
        self._long_stop = None
        self._long_target = None
        self._short_stop = None
        self._short_target = None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_reference(self) -> float | None:
        """Return the actual average entry price of the strategy position, if recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        return entry if entry > 0.0 else None

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot (never assumes flat)."""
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
        self.unsubscribe_bars(self.config.bar_type)
