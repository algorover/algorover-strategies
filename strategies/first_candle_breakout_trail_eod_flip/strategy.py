from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)

STRATEGY_SLUG = "first-candle-breakout-trail-eod-flip"


class FirstCandleBreakoutTrailEodFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    start_hour: int = 9
    start_minute: int = 15
    end_hour: int = 15
    end_minute: int = 30
    trail_stop_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FirstCandleBreakoutTrailEodFlip(Strategy):
    """First-candle breakout with range trailing stop and EOD flat.

    FMZ index 5681 (首个蜡烛突破-动态追踪止损与收盘平仓策略). Records the bar at
    ``start_hour:start_minute`` UTC as the session first candle, enters once per
    day on close breakout after that hour, trails stop by ``range * multiplier``,
    and closes at ``end_hour:end_minute``. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``. Session clock uses UTC bar timestamps.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The ratcheting trailing stop (initialised at the entry
    close minus/plus ``range * multiplier``) and the EOD close cancel open orders and
    close reduce-only through a persistent latch until the account is actually flat with
    nothing pending. An open position without recorded trade state (restart or a
    session-date rollover) has no reconstructable trailing stop and is closed through the
    same latch. No entry is taken when the first candle has zero range, because the
    trailing-stop distance would then be undefined.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (notional_fraction 0.3 →
    order_fraction 0.3 at leverage 1), exit latch, unprotected-position close and
    zero-range entry guard.
    """

    def __init__(self, config: FirstCandleBreakoutTrailEodFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.trail_stop_multiplier < 0.01:
            raise ValueError("trail_stop_multiplier must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._first_high: float | None = None
        self._first_low: float | None = None
        self._trade_taken = False
        self._trade_direction = 0
        self._trail_stop = 0.0
        self._trail_distance = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        bar_date = bar_time.date()
        if self._session_date is not None and bar_date != self._session_date:
            self._reset_day_state()

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hour = bar_time.hour
        minute = bar_time.minute
        start_hour = int(self.config.start_hour)
        start_minute = int(self.config.start_minute)
        end_hour = int(self.config.end_hour)
        end_minute = int(self.config.end_minute)

        if hour == start_hour and minute == start_minute:
            self._first_high = high
            self._first_low = low
            self._trade_taken = False
            self._trade_direction = 0
            self._trail_stop = 0.0
            self._trail_distance = 0.0

        self._session_date = bar_date
        has_range = self._first_high is not None and self._first_low is not None
        if has_range:
            candle_range = self._first_high - self._first_low
            self._trail_distance = candle_range * float(self.config.trail_stop_multiplier)

        if not trade:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = False
        if in_position:
            recorded = has_range and self._trail_distance > 0.0 and (
                (self._trade_direction == 1 and is_long)
                or (self._trade_direction == -1 and is_short)
            )
            if not recorded:
                # Restart or session rollover: no trailing stop to rebuild; exit instead.
                exit_now = True
            elif is_long:
                self._trail_stop = max(self._trail_stop, close - self._trail_distance)
                exit_now = self._trail_stop > 0.0 and close <= self._trail_stop
            else:
                if self._trail_stop <= 0.0:
                    self._trail_stop = close + self._trail_distance
                else:
                    self._trail_stop = min(self._trail_stop, close + self._trail_distance)
                exit_now = close >= self._trail_stop
            if not exit_now and hour == end_hour and minute == end_minute and self._trade_taken:
                exit_now = True
        if self._exit_pending or exit_now:
            self._trade_direction = 0
            if self._latch_exit(in_position):
                return
            in_position = False

        if not has_range or self._has_pending():
            return
        if in_position or self._trade_taken or self._trail_distance <= 0.0:
            return

        long_condition = (
            close > self._first_high
            and not self._trade_taken
            and hour > start_hour
        )
        short_condition = (
            close < self._first_low
            and not self._trade_taken
            and hour > start_hour
        )

        if long_condition:
            self._enter(OrderSide.BUY, close)
            self._trail_stop = close - self._trail_distance
            self._trade_taken = True
            self._trade_direction = 1
        elif short_condition:
            self._enter(OrderSide.SELL, close)
            self._trail_stop = close + self._trail_distance
            self._trade_taken = True
            self._trade_direction = -1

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

    def _reset_day_state(self) -> None:
        self._first_high = None
        self._first_low = None
        self._trade_taken = False
        self._trade_direction = 0
        self._trail_stop = 0.0
        self._trail_distance = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._session_date = None
        self._exit_pending = False
        self._reset_day_state()
