from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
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


def _bar_ny(bar: Bar) -> datetime:
    ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
    return ts.astimezone(ZoneInfo("America/New_York"))


def _is_eod_flatten(bar: Bar) -> bool:
    """Pine flattens at 15:55 NY; on 1h bars use the 15:00 session bar onward."""
    ny = _bar_ny(bar)
    return ny.hour >= 15


STRATEGY_SLUG = "or-limit-breakout-bracket"


class OrLimitBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tp_multiplier: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OrLimitBreakoutBracket(Strategy):
    """Opening-range limit entry with range-edge stop and R-multiple take-profit.

    FMZ index 3789 (Multi-Timeframe-Opening-Range-Breakout-Strategy-with-Limit-Entry-
    and-Automated-Risk-Management.md). After the session opening window locks high/low,
    a full breakout sets direction; limit-style entry at the range edge with stop on the
    opposite edge and take-profit at ``tp_multiplier`` times risk. Source ``period: 4m``
    (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL``; NY 9:30–9:35 opening window maps to
    the 09:00–10:00 NY hour bar; 15:55 EOD flat → flatten from the 15:00 NY hour bar.
    Pine ``strategy.entry(..., limit=)`` approximated with same-bar touch of the limit level.

    Changelog:
    - 2026-09-26: Strategy Refactor V3 managed sizing (shared capital-fraction decision
      with the Runtime exposure snapshot), bracket exit latch (cancel open orders, keep
      closing reduce-only until flat with nothing pending) and restart protection: an
      open position without range-edge bracket state is closed through the latch.
    - 2026-08-17: Session anchor was UTC midnight/23:00 EOD — fixed to America/New_York.
    """

    def __init__(self, config: OrLimitBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._opening_high: float | None = None
        self._opening_low: float | None = None
        self._range_locked = False
        self._direction_set = False
        self._direction_up = False
        self._order_placed = False
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0
        self._interim_max = 0.0
        self._interim_min = 0.0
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
            self._sync_session(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exiting = False
        if self._exit_pending or (in_position and self._bracket_hit(high, low)):
            self._clear_trade_state()
            exiting = self._latch_exit(in_position)
        elif _is_eod_flatten(bar) and in_position:
            self._clear_trade_state()
            exiting = self._latch_exit(in_position)

        self._sync_session(bar, trade=True)
        if exiting or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            return

        if not self._direction_set or self._order_placed:
            return

        if self._direction_up and self.config.allow_long and low <= self._entry_price:
            self._enter(OrderSide.BUY, self._entry_price)
            self._order_placed = True
        elif not self._direction_up and self.config.allow_short and high >= self._entry_price:
            self._enter(OrderSide.SELL, self._entry_price)
            self._order_placed = True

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

    def _sync_session(self, bar: Bar, *, trade: bool) -> None:
        ny = _bar_ny(bar)
        session_date = ny.date()
        if self._session_date != session_date:
            if self._session_date is not None and trade:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_day()
            self._session_date = session_date

        high = bar.high.as_double()
        low = bar.low.as_double()

        if ny.hour == 9 and not self._range_locked:
            if self._opening_high is None:
                self._opening_high = high
                self._opening_low = low
            else:
                self._opening_high = max(self._opening_high, high)
                self._opening_low = min(self._opening_low, low)
        elif ny.hour >= 10 and not self._range_locked and self._opening_high is not None:
            self._range_locked = True

        if (
            trade
            and self._range_locked
            and not self._direction_set
            and self._opening_high is not None
            and self._opening_low is not None
        ):
            fully_above = low > self._opening_high and high > self._opening_high
            fully_below = high < self._opening_low and low < self._opening_low
            if fully_above or fully_below:
                self._direction_up = fully_above
                self._direction_set = True
                self._interim_max = high
                self._interim_min = low
                mult = float(self.config.tp_multiplier)
                if self._direction_up:
                    self._entry_price = self._opening_high
                    self._stop_price = self._opening_low
                    risk = self._entry_price - self._stop_price
                    self._target_price = self._entry_price + mult * risk
                    if self._interim_max > self._target_price:
                        self._target_price = self._interim_max
                else:
                    self._entry_price = self._opening_low
                    self._stop_price = self._opening_high
                    risk = self._stop_price - self._entry_price
                    self._target_price = self._entry_price - mult * risk
                    if self._interim_min < self._target_price:
                        self._target_price = self._interim_min

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._target_price <= 0.0:
            # Open position without bracket state (e.g. after a restart): exit, never hold
            # unprotected.
            return True
        if self.portfolio.is_net_long(self.config.instrument_id):
            return low <= self._stop_price or high >= self._target_price
        if self.portfolio.is_net_short(self.config.instrument_id):
            return high >= self._stop_price or low <= self._target_price
        return False

    def _clear_trade_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0

    def _reset_day(self) -> None:
        self._opening_high = None
        self._opening_low = None
        self._range_locked = False
        self._direction_set = False
        self._direction_up = False
        self._order_placed = False
        self._interim_max = 0.0
        self._interim_min = 0.0
        self._clear_trade_state()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._session_date = None
        self._reset_day()
