from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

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

_NY = ZoneInfo("America/New_York")


STRATEGY_SLUG = "orb-ny-session-bracket-flip"


class OrbNySessionBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trade_on_monday: bool = False
    trade_on_tuesday: bool = True
    trade_on_wednesday: bool = True
    trade_on_thursday: bool = False
    trade_on_friday: bool = True
    or_stop_fraction: PositiveFloat = 0.5
    target_rr_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrbNySessionBracketFlip(Strategy):
    """New York opening-range breakout with half-OR stop and 3R target.

    FMZ index 5760 (高频动态开盘区间突破交易策略-Dynamic-Opening-Range-Breakout-High-
    Frequency-Trading-Strategy.md). Accumulate 9:30-9:44 America/New_York high/low;
    after 9:45 until noon enter long on close above OR high or short below OR low with
    stop at half the OR width and target at 3× stop distance; one trade per session day;
    flat at 16:00 NY. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The half-range stop is the loss exit; bracket and 16:00
    exits latch (cancel open orders, keep closing reduce-only) until actually flat with
    nothing pending. An open position without bracket state (for example after a
    restart) is closed through the same latch rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: OrbNySessionBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.or_stop_fraction < 0.01:
            raise ValueError("or_stop_fraction must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_key: datetime.date | None = None
        self._or_high: float | None = None
        self._or_low: float | None = None
        self._range_established = False
        self._trade_taken_today = False
        self._stop_price = 0.0
        self._target_price = 0.0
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._exit_pending or (in_position and self._bracket_hit(high, low, is_long=is_long)):
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._is_close_all(bar.ts_event):
            if in_position:
                self._clear_brackets()
                self._latch_exit(in_position)
            return

        if self._has_pending() or (not long_sig and not short_sig):
            return

        or_high = self._or_high
        or_low = self._or_low
        if or_high is None or or_low is None:
            return
        stop_size = float(self.config.or_stop_fraction) * (or_high - or_low)
        target_size = float(self.config.target_rr_mult) * stop_size

        if long_sig and not is_long:
            side = OrderSide.BUY
            stop_price, target_price = or_high - stop_size, close + target_size
        elif short_sig and not is_short:
            side = OrderSide.SELL
            stop_price, target_price = or_low + stop_size, close - target_size
        else:
            return
        self._stop_price = stop_price
        self._target_price = target_price
        self._trade_taken_today = True
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._target_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._target_price
        return high >= self._stop_price or low <= self._target_price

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

    def _ny_dt(self, ts_event: int) -> datetime:
        return datetime.fromtimestamp(ts_event / 1_000_000_000, tz=_NY)

    def _is_trading_day(self, dt: datetime) -> bool:
        wd = dt.weekday()
        return (
            (wd == 0 and self.config.trade_on_monday)
            or (wd == 1 and self.config.trade_on_tuesday)
            or (wd == 2 and self.config.trade_on_wednesday)
            or (wd == 3 and self.config.trade_on_thursday)
            or (wd == 4 and self.config.trade_on_friday)
        )

    def _is930(self, dt: datetime) -> bool:
        return dt.hour == 9 and dt.minute == 30

    def _is945(self, dt: datetime) -> bool:
        return dt.hour == 9 and dt.minute == 45

    def _in_or_session(self, dt: datetime) -> bool:
        return dt.hour == 9 and 30 <= dt.minute < 45

    def _before_noon(self, dt: datetime) -> bool:
        return dt.hour < 12

    def _is_close_all(self, ts_event: int) -> bool:
        dt = self._ny_dt(ts_event)
        return dt.hour == 16 and dt.minute == 0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        dt = self._ny_dt(bar.ts_event)
        session_key = dt.date()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if self._is930(dt):
            self._session_key = session_key
            self._or_high = None
            self._or_low = None
            self._range_established = False
            self._trade_taken_today = False

        trading_day = self._is_trading_day(dt)
        if trading_day:
            if self._in_or_session(dt):
                self._or_high = high if self._or_high is None else max(self._or_high, high)
                self._or_low = low if self._or_low is None else min(self._or_low, low)
            if self._is945(dt) and self._or_high is not None and self._or_low is not None:
                self._range_established = True

        long_sig = short_sig = False
        if (
            trade
            and trading_day
            and self._range_established
            and self._or_high is not None
            and self._or_low is not None
            and self._before_noon(dt)
            and not self._trade_taken_today
        ):
            if close > self._or_high:
                long_sig = True
            elif close < self._or_low:
                short_sig = True
        return long_sig, short_sig

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._target_price = 0.0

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._session_key = None
        self._or_high = None
        self._or_low = None
        self._range_established = False
        self._trade_taken_today = False
        self._clear_brackets()
