from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "prev-day-range-breakout-bracket-flip"


class PrevDayRangeBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 0.125
    stop_loss_pct: PositiveFloat = 0.125
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PrevDayRangeBreakoutBracketFlip(Strategy):
    """Previous-day high/low close breakout with symmetric percent brackets.

    FMZ index 4709 (日线区间突破单向交易策略-Daily-Range-Breakout-Single-Direction-Trading-Strategy.md).
    Long when close exceeds prior day high; short when close breaks prior day low; at most one
    breakout and one breakdown trade per session day. Pine 50 US30 points (~0.125% at 40k)
    become ``take_profit_pct`` / ``stop_loss_pct``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` sizing replaces percent-of-equity sizing.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the source
    stop latches until flat; a missing bracket (restart) is rebuilt from the actual average
    entry; an entry after a take-profit close opens only once flat.
    """

    def __init__(self, config: PrevDayRangeBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._bracket_side: OrderSide | None = None
        self.signal_bar_type = config.bar_type
        self._session_date: date | None = None
        self._prev_day_high: float | None = None
        self._prev_day_low: float | None = None
        self._breakout_traded = False
        self._breakdown_traded = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        # An entry that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        bar_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()
        if self._session_date is not None and bar_date != self._session_date:
            self._breakout_traded = False
            self._breakdown_traded = False
        self._session_date = bar_date

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_high = self._prev_day_high
        prev_low = self._prev_day_low

        if trade and not self._risk_exit(bar) and not self._has_pending():
            self._trade(close, high, low, prev_high, prev_low)

        self._prev_day_high = high
        self._prev_day_low = low

    def _trade(
        self,
        close: float,
        high: float,
        low: float,
        prev_high: float | None,
        prev_low: float | None,
    ) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        closing = False
        if is_long or is_short:
            if not self._take_profit_hit(high, low, is_long=is_long):
                return
            # Take-profit: close reduce-only; a same-bar entry opens only once flat.
            self._clear_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            closing = True

        long_cond = prev_high is not None and close > prev_high and not self._breakout_traded
        short_cond = prev_low is not None and close < prev_low and not self._breakdown_traded
        if long_cond:
            side = OrderSide.BUY
            self._breakout_traded = True
        elif short_cond:
            side = OrderSide.SELL
            self._breakdown_traded = True
        else:
            return
        if closing:
            self._deferred_entry = (side, close)
        else:
            self._enter(side, close)

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._bracket_side = side
        if side == OrderSide.BUY:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _clear_brackets(self) -> None:
        self._bracket_side = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source percent stop; rebuilt from avg_px_open when no bracket is recorded."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side or self._stop_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            # Restart or unrecorded bracket: rebuild both legs from the actual average entry.
            self._set_brackets(side, entry)
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the source stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        # The bracket is armed from the signal close only when the entry is actually submitted.
        self._set_brackets(side, price)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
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
        self._session_date = None
        self._prev_day_high = None
        self._prev_day_low = None
        self._breakout_traded = False
        self._breakdown_traded = False
        self._clear_brackets()
