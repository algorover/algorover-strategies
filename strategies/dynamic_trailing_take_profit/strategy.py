from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-trailing-take-profit"


class DynamicTrailingTakeProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 14
    slow_period: PositiveInt = 28
    atr_length: PositiveInt = 7
    atr_multiplier: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class DynamicTrailingTakeProfit(Strategy):
    """Trade SMA crosses with a one-bar-lagged dynamic ATR take-profit.

    A bullish cross enters long and a bearish cross enters short. An opposite
    cross reverses the position. While a position is open, the next bar uses a
    take-profit level derived from the prior bar high or low and the current ATR.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Reversals (and a cross on a take-profit bar) close
    reduce-only first and open only after ``on_position_closed`` proves the account flat
    with no pending orders. A percent stop from the actual average fill, checked on
    completed bars, latches an exit (cancel open orders, keep closing reduce-only) until
    flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, stop_loss_pct, close-then-open
    reversal and exit latch.
    """

    def __init__(self, config: DynamicTrailingTakeProfitConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_period))
        self._slow = SimpleMovingAverage(int(config.slow_period))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._long_take_profit: float | None = None
        self._short_take_profit: float | None = None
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
            self._advance_indicators(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        previous_high = self._previous_high
        previous_low = self._previous_low
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        pending = self._has_pending()
        closing = False

        bullish, bearish = self._advance_indicators(bar, trade=True)

        if self._exit_pending:
            if self._latch_exit(in_position):
                self._clear_take_profit()
                return
            is_long = is_short = in_position = False
            pending = False

        if in_position:
            entry = self._average_entry()
            if entry is None or self.stop_loss_hit(
                long=is_long, high=high, low=low, average_entry=entry,
                stop_loss_pct=float(self.config.stop_loss_pct),
            ):
                # Stop or net position without a strategy position record: exit, no entry.
                self._latch_exit(True)
                self._clear_take_profit()
                return

        if is_long and self.take_profit_hit(
            long=True,
            high=high,
            low=low,
            level=self._long_take_profit,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_take_profit()
            is_long = False
            closing = True
        elif is_short and self.take_profit_hit(
            long=False,
            high=high,
            low=low,
            level=self._short_take_profit,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_take_profit()
            is_short = False
            closing = True

        if not pending:
            if bullish and not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    closing = True
                self._open_or_defer(OrderSide.BUY, close, closing=closing)
                self._clear_take_profit()
            elif bearish and not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    closing = True
                self._open_or_defer(OrderSide.SELL, close, closing=closing)
                self._clear_take_profit()

        # Pine recalculates the replacement limit after processing each closed bar.
        if self._atr.initialized:
            offset = float(self._atr.value) * float(self.config.atr_multiplier)
            self._update_take_profit(
                is_long=is_long,
                is_short=is_short,
                previous_high=previous_high,
                previous_low=previous_low,
                offset=offset,
            )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _open_or_defer(self, side: OrderSide, price: float, *, closing: bool) -> None:
        if closing:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            return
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    @staticmethod
    def stop_loss_hit(
        *, long: bool, high: float, low: float, average_entry: float, stop_loss_pct: float,
    ) -> bool:
        """Return whether a completed bar reached the percent stop from the average fill."""
        if long:
            return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)

    def _advance_indicators(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        """Update indicators and return ``(bullish_cross, bearish_cross)``."""
        close = bar.close.as_double()
        prior_fast = self._previous_fast
        prior_slow = self._previous_slow

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.handle_bar(bar)

        bullish = False
        bearish = False
        if self._fast.initialized and self._slow.initialized:
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            if trade and prior_fast is not None and prior_slow is not None:
                bullish = prior_fast <= prior_slow and fast > slow
                bearish = prior_fast >= prior_slow and fast < slow
            self._previous_fast = fast
            self._previous_slow = slow

        self._previous_high = bar.high.as_double()
        self._previous_low = bar.low.as_double()
        return bullish, bearish

    def _update_take_profit(
        self,
        *,
        is_long: bool,
        is_short: bool,
        previous_high: float | None,
        previous_low: float | None,
        offset: float,
    ) -> None:
        if is_long and previous_high is not None:
            self._long_take_profit = self.long_take_profit_level(previous_high, offset)
            self._short_take_profit = None
        elif is_short and previous_low is not None:
            self._short_take_profit = self.short_take_profit_level(previous_low, offset)
            self._long_take_profit = None
        else:
            self._clear_take_profit()

    @staticmethod
    def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> tuple[bool, bool]:
        """Return ``(bullish_cross, bearish_cross)`` for two completed samples."""
        return (
            previous_fast <= previous_slow and fast > slow,
            previous_fast >= previous_slow and fast < slow,
        )

    @staticmethod
    def long_take_profit_level(previous_high: float, atr_offset: float) -> float:
        return previous_high + atr_offset

    @staticmethod
    def short_take_profit_level(previous_low: float, atr_offset: float) -> float:
        return previous_low - atr_offset

    @staticmethod
    def take_profit_hit(*, long: bool, high: float, low: float, level: float | None) -> bool:
        if level is None:
            return False
        return high >= level if long else low <= level

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _clear_take_profit(self) -> None:
        self._long_take_profit = None
        self._short_take_profit = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._previous_high = None
        self._previous_low = None
        self._clear_take_profit()
        self._exit_pending = False
        self._deferred_entry = None
