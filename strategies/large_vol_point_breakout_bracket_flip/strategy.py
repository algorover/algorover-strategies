from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


def _in_session(
    bar_time: datetime,
    start_hour: int,
    start_minute: int,
    end_hour: int,
    end_minute: int,
) -> bool:
    if bar_time.tzinfo is None:
        bar_time = bar_time.replace(tzinfo=timezone.utc)
    utc = bar_time.astimezone(timezone.utc)
    hour, minute = utc.hour, utc.minute
    after_start = hour > start_hour or (hour == start_hour and minute >= start_minute)
    before_end = hour < end_hour or (hour == end_hour and minute <= end_minute)
    return after_start and before_end


STRATEGY_SLUG = "large-vol-point-breakout-bracket-flip"


class LargeVolPointBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    move_threshold_pct: PositiveFloat = 0.001
    target_pct: PositiveFloat = 0.001
    stop_pct: PositiveFloat = 0.001
    buffer_pct: PositiveFloat = 0.00005
    session_start_hour: int = 9
    session_start_minute: int = 15
    session_end_hour: int = 14
    session_end_minute: int = 30
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LargeVolPointBreakoutBracketFlip(Strategy):
    """30m big-body breakout with point thresholds converted to price pct brackets.

    FMZ index 4345 (Large-Volatility-Breakout-Dual-Direction-Trading-Strategy-Point-Based-Threshold-Entry-System.md).
    Pine: ``request.security(..., \"30\", ...)`` drives signals; big bullish body arms a buy-stop
    at ``high + buffer`` with fixed-point target/stop (100 pts on BTC → ``_pct`` defaults).
    Long on upward breakout, short on downward; session window 09:15–14:30 on the 30m clock.
    Source TF 30m → ``30-MINUTE-LAST-EXTERNAL``. Pine point literals → pct (B-class).
    2026-08-19: arm triggers then same-bar breakout check (Pine stop fill on signal bar).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 0.30 maps to ``order_fraction``
    0.30 at venue leverage 1); entries only from flat with no pending orders, so there is
    one position and no same-bar reversal. The source percent stop/target brackets are the
    loss exit; a bracket hit latches (cancel open orders, keep closing reduce-only) until
    flat with nothing pending. After a restart without recorded brackets for the held
    side, they are rebuilt from the actual average entry price (``avg_px_open``); a
    position without a strategy position record is closed.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart bracket rebuild
    and exit latch.
    """

    def __init__(self, config: LargeVolPointBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_pct < 1.0:
            raise ValueError("stop_pct must be a fraction of at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._long_trigger: float | None = None
        self._long_tp: float | None = None
        self._long_sl: float | None = None
        self._short_trigger: float | None = None
        self._short_tp: float | None = None
        self._short_sl: float | None = None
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
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._on_signal_bar(bar, trade=True)

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)

        if not trade:
            return
        if self._risk_exit():
            return
        if not self._has_pending():
            self._check_brackets(high, low)
        if self.portfolio.is_flat(self.config.instrument_id):
            self._clear_armed()
            if _in_session(
                bar_time,
                int(self.config.session_start_hour),
                int(self.config.session_start_minute),
                int(self.config.session_end_hour),
                int(self.config.session_end_minute),
            ):
                move_thr = close * float(self.config.move_threshold_pct)
                body_long = close - open_px
                body_short = open_px - close
                if body_long >= move_thr:
                    entry = high + close * float(self.config.buffer_pct)
                    self._long_trigger = entry
                    self._long_tp = entry + close * float(self.config.target_pct)
                    self._long_sl = entry - close * float(self.config.stop_pct)
                if body_short >= move_thr:
                    entry = low - close * float(self.config.buffer_pct)
                    self._short_trigger = entry
                    self._short_tp = entry - close * float(self.config.target_pct)
                    self._short_sl = entry + close * float(self.config.stop_pct)

        if not self._has_pending():
            self._check_armed_entries(high, low, close)

    def _check_armed_entries(self, high: float, low: float, close: float) -> None:
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        if self._long_trigger is not None and high >= self._long_trigger:
            tp, sl = self._long_tp, self._long_sl
            self._clear_armed()
            self._enter(OrderSide.BUY, close)
            self._long_tp, self._long_sl = tp, sl
        elif self._short_trigger is not None and low <= self._short_trigger:
            tp, sl = self._short_tp, self._short_sl
            self._clear_armed()
            self._enter(OrderSide.SELL, close)
            self._short_tp, self._short_sl = tp, sl

    def _risk_exit(self) -> bool:
        """Rebuild missing brackets after a restart and run the exit latch.

        Returns True while an exit is in progress.
        """
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if in_position and not self._exit_pending:
            if (is_long and self._long_sl is None) or (not is_long and self._short_sl is None):
                self._restore_brackets(is_long)
        if self._exit_pending:
            return self._latch_exit(in_position)
        return False

    def _restore_brackets(self, is_long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_pending = True
            return
        target = entry * float(self.config.target_pct)
        stop = entry * float(self.config.stop_pct)
        if is_long:
            self._long_tp, self._long_sl = entry + target, entry - stop
        else:
            self._short_tp, self._short_sl = entry - target, entry + stop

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

    def _check_brackets(self, high: float, low: float) -> None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            if self._long_tp is not None and high >= self._long_tp:
                self._clear_brackets()
                self._latch_exit(True)
            elif self._long_sl is not None and low <= self._long_sl:
                self._clear_brackets()
                self._latch_exit(True)
        elif self.portfolio.is_net_short(self.config.instrument_id):
            if self._short_tp is not None and low <= self._short_tp:
                self._clear_brackets()
                self._latch_exit(True)
            elif self._short_sl is not None and high >= self._short_sl:
                self._clear_brackets()
                self._latch_exit(True)

    def _clear_armed(self) -> None:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._long_trigger = None
            self._short_trigger = None

    def _clear_brackets(self) -> None:
        self._long_tp = None
        self._long_sl = None
        self._short_tp = None
        self._short_sl = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._clear_armed()
        self._clear_brackets()
