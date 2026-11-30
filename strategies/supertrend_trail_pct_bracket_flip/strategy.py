from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-trail-pct-bracket-flip"


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)``."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction


class SupertrendTrailPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    stop_loss_offset_pct: PositiveFloat = 0.025
    take_profit_offset_pct: PositiveFloat = 0.25
    long_trail_pct: PositiveFloat = 0.91
    short_trail_pct: PositiveFloat = 1.01
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendTrailPctBracketFlip(Strategy):
    """Supertrend flip with trailing pct exit and entry bar bracket.

    FMZ index 5350 (超越移动止损盈利策略Supertrend-Moving-Stop-Loss-Take-Profit-Strategy.md).
    Long on ``ta.change(direction) < 0``; short on ``> 0``; trailing close when
    ``close < close[1]*LongTrailProfit`` / ``close > close[1]*ShortTrailProfit``;
    bracket stop/limit from entry bar low/high. Pine absolute stop/profit amounts
    (1500/15000 points) converted to ``stop_loss_offset_pct`` / ``take_profit_offset_pct``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-21: refresh entry bar bracket on every ST re-entry signal.

    Changelog 2026-09-26 (Strategy Refactor V3): opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (replacing the account-balance ``notional_fraction``). A flip against an open
    position closes it reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    entry-bar stop remains the loss exit; every exit (stop, limit or trailing close)
    latches reduce-only closes until flat with nothing pending. After a restart a
    position with no recorded bracket gets it rebuilt from the actual average fill
    (``avg_px_open`` with the same pct offsets); a position without a strategy record is
    closed. ``on_stop`` cancels orders and closes reduce-only.
    """

    def __init__(self, config: SupertrendTrailPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.001 <= config.stop_loss_offset_pct < 1.0:
            raise ValueError("stop_loss_offset_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._prev_direction: int | None = None
        self._prev_close: float | None = None
        self._stop_price: float | None = None
        self._limit_price: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        unprotected = (
            in_position
            and not self._exit_pending
            and self._stop_price is None
            and not self._restore_bracket(is_long=is_long)
        )
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_entry, short_entry, trail_exit = signals
        if is_long:
            if trail_exit or (
                self._stop_price is not None and low <= self._stop_price
            ) or (self._limit_price is not None and high >= self._limit_price):
                self._stop_price = self._limit_price = None
                self._latch_exit(True)
                return
        if is_short:
            if trail_exit or (
                self._stop_price is not None and high >= self._stop_price
            ) or (self._limit_price is not None and low <= self._limit_price):
                self._stop_price = self._limit_price = None
                self._latch_exit(True)
                return

        if long_entry:
            if is_short:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
            self._stop_price = low * (1.0 - float(self.config.stop_loss_offset_pct))
            self._limit_price = high * (1.0 + float(self.config.take_profit_offset_pct))
        elif short_entry:
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
            self._stop_price = high * (1.0 + float(self.config.stop_loss_offset_pct))
            self._limit_price = low * (1.0 - float(self.config.take_profit_offset_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        direction = self._supertrend.update(high, low, close)
        if direction is None or self._prev_direction is None:
            if direction is not None:
                self._prev_direction = direction
            return None

        dir_change = direction - self._prev_direction
        self._prev_direction = direction
        long_entry = dir_change < 0
        short_entry = dir_change > 0
        trail_exit = False
        prev_close = self._prev_close
        self._prev_close = close
        if trade and prev_close is not None:
            if self.portfolio.is_net_long(self.config.instrument_id):
                trail_exit = close < prev_close * float(self.config.long_trail_pct)
            elif self.portfolio.is_net_short(self.config.instrument_id):
                trail_exit = close > prev_close * float(self.config.short_trail_pct)
        if not trade:
            return None
        return long_entry, short_entry, trail_exit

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
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def _restore_bracket(self, *, is_long: bool) -> bool:
        """Rebuild a lost bracket (restart) from the actual average fill.

        Returns False for a net position without a strategy position record.
        """
        entry = self._entry_price()
        if entry is None:
            return False
        stop = float(self.config.stop_loss_offset_pct)
        profit = float(self.config.take_profit_offset_pct)
        if is_long:
            self._stop_price = entry * (1.0 - stop)
            self._limit_price = entry * (1.0 + profit)
        else:
            self._stop_price = entry * (1.0 + stop)
            self._limit_price = entry * (1.0 - profit)
        return True

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._supertrend = _PineSupertrend(
            int(self.config.atr_period),
            float(self.config.supertrend_factor),
        )
        self._prev_direction = None
        self._prev_close = None
        self._stop_price = self._limit_price = None
        self._exit_pending = False
        self._deferred_entry = None
