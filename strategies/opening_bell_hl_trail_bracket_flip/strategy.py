from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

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


STRATEGY_SLUG = "opening-bell-hl-trail-bracket-flip"


class OpeningBellHlTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bell_hour: int = 13
    bell_minute: int = 30
    trade_start_minute: int = 40
    trade_end_hour: int = 20
    trailing_stop_pct: PositiveFloat = 0.15
    take_profit_pct: PositiveFloat = 0.30
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OpeningBellHlTrailBracketFlip(Strategy):
    """Opening-bell high/low first-breakout with trailing and fixed brackets.

    FMZ index 4713 (早盘高低点突破动态追踪策略-Opening-Bell-High-Low-Breakout-Dynamic-Trailing-Strategy.md).
    Pine records the 8:30 AM Eastern candle high/low, allows one close breakout
    between 8:40 and 15:00 while price remains outside the bell range, and manages
    exits with trailing stop plus fixed stop/limit. Pine ``barssince(outside)==0``
    means the current bar is outside the range, not a one-shot first-break flag.
    8:30 AM EST → ``bell_hour`` 13 UTC (winter +5). Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. Pine tick/point exits become percent brackets.
    ``order_fraction`` replaces sizing.

    Changelog:
    - 2026-08-19: Drop erroneous ``_first_breakout_seen`` gate; match Pine outside-bar entry.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). Entries happen only when flat (no reversal).
    The percent stop/target are fixed from the entry close; when they are missing (after
    the date roll that resets the session, or a restart) they are rebuilt from the actual
    average entry (``avg_px_open``); a net position without a strategy position record is
    closed. Exits are checked on every completed bar, including before the day's bell
    range exists, and stop/target/trailing exits cancel open orders and latch reduce-only
    closes until flat with nothing pending.
    """

    def __init__(self, config: OpeningBellHlTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.01 <= config.trailing_stop_pct < 100:
            raise ValueError("trailing_stop_pct must be at least 0.01 and below 100")
        if not 0.01 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._bell_high: float | None = None
        self._bell_low: float | None = None
        self._trade_taken_today = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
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
            self._reset_session()
        self._session_date = bar_date

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hour = bar_time.hour
        minute = bar_time.minute

        bell_hour = int(self.config.bell_hour)
        bell_min = int(self.config.bell_minute)
        if hour == bell_hour and minute == bell_min:
            self._bell_high = high
            self._bell_low = low

        trail_ratio = float(self.config.trailing_stop_pct) / 100.0
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        sl_ratio = float(self.config.stop_loss_pct) / 100.0

        is_long = False
        is_short = False
        if trade:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            in_position = is_long or is_short
            unprotected = in_position and not self._ensure_exits(is_long)
            if self._exit_pending or unprotected:
                if self._latch_exit(in_position):
                    return
                is_long = is_short = False

        # Exits run before the bell range check so a carried position stays protected.
        if trade and not self._has_pending() and (is_long or is_short):
            if is_long:
                self._trail_stop = max(self._trail_stop, close * (1.0 - trail_ratio))
                bracket_stop = self._stop_price > 0.0 and low <= self._stop_price
                bracket_tp = self._take_profit_price > 0.0 and high >= self._take_profit_price
                trail_hit = self._trail_stop > 0.0 and close <= self._trail_stop
                if bracket_stop or bracket_tp or trail_hit:
                    self._latch_exit(True)
                    return
            elif is_short:
                self._trail_stop = min(self._trail_stop, close * (1.0 + trail_ratio)) if self._trail_stop > 0.0 else close * (1.0 + trail_ratio)
                bracket_stop = self._stop_price > 0.0 and high >= self._stop_price
                bracket_tp = self._take_profit_price > 0.0 and low <= self._take_profit_price
                trail_hit = self._trail_stop > 0.0 and close >= self._trail_stop
                if bracket_stop or bracket_tp or trail_hit:
                    self._latch_exit(True)
                    return

        if self._bell_high is None or self._bell_low is None:
            return

        trade_start = int(self.config.trade_start_minute)
        trade_end = int(self.config.trade_end_hour)
        in_window = (hour == bell_hour and minute >= trade_start) or (hour > bell_hour and hour < trade_end)

        long_entry = (
            close > self._bell_high
            and not self._trade_taken_today
            and in_window
        )
        short_entry = (
            close < self._bell_low
            and not self._trade_taken_today
            and in_window
        )

        if trade and not self._has_pending() and not is_long and not is_short:
            if long_entry:
                if self._enter(OrderSide.BUY, close):
                    self._stop_price = close * (1.0 - sl_ratio)
                    self._take_profit_price = close * (1.0 + tp_ratio)
                    self._trail_stop = close * (1.0 - trail_ratio)
                self._trade_taken_today = True
            elif short_entry:
                if self._enter(OrderSide.SELL, close):
                    self._stop_price = close * (1.0 + sl_ratio)
                    self._take_profit_price = close * (1.0 - tp_ratio)
                    self._trail_stop = close * (1.0 + trail_ratio)
                self._trade_taken_today = True

    def _ensure_exits(self, is_long: bool) -> bool:
        """Rebuild missing percent exits from the actual average entry.

        Returns False when no strategy position record exists (position must be closed).
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            sl_ratio = float(self.config.stop_loss_pct) / 100.0
            tp_ratio = float(self.config.take_profit_pct) / 100.0
            if is_long:
                self._stop_price = entry * (1.0 - sl_ratio)
                self._take_profit_price = entry * (1.0 + tp_ratio)
            else:
                self._stop_price = entry * (1.0 + sl_ratio)
                self._take_profit_price = entry * (1.0 - tp_ratio)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._clear_exits()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reset_session(self) -> None:
        self._bell_high = None
        self._bell_low = None
        self._trade_taken_today = False
        self._clear_exits()

    def _clear_exits(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0

    def _has_pending(self) -> bool:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._session_date = None
        self._reset_session()
        self._exit_pending = False
