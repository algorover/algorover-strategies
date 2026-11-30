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


STRATEGY_SLUG = "hourly-daily-gap-bracket-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class HourlyDailyGapBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    body_stop_factor: PositiveFloat = 1.382
    reward_risk_multiple: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class HourlyDailyGapBracketFlip(Strategy):
    """Hourly uptrend with prior-day gap long bracket; downtrend shorts.

    FMZ index 3633 (Trend-Following-Strategy-with-Stop-Loss-and-Take-Profit.md).
    Long when hourly uptrend and prior daily bullish gap-up; bracket stop/take
    from prior daily body. ``isDowntrend`` opens short each bar without filter.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; daily feed
    ``1-DAY-LAST-EXTERNAL``. Pine ``strategy.exit(loss=, profit=)`` values are
    treated as price levels (body-derived), not ticks. Daily gap uses
    ``getPrevDayClose()[1]`` as the prior *hourly* sample of the daily series
    (true mainly at the daily update), not ``daily[-2]`` all day.

    Changelog 2026-08-17: initial port; Pine absolute SL/TP kept (prev-day derived).
    Review 2026-08-17: chart-bar ``[1]`` on daily security; refresh long
    brackets on every hourly uptrend bar.
    Changelog 2026-09-26: Strategy Refactor V3 — opening orders go only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot; a
    signal against an open position closes it reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. Because the long bracket
    re-anchors on prior-day levels and shorts have no source stop, the added
    ``stop_loss_pct`` closes either side when a completed bar breaches that distance
    from the actual average entry (so it also covers a restart); a net position without
    a strategy position record is closed. Exits latch until flat with nothing pending.
    """

    def __init__(self, config: HourlyDailyGapBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._prev_hourly_close: float | None = None
        self._daily_closes: deque[float] = deque(maxlen=4)
        self._daily_opens: deque[float] = deque(maxlen=4)
        self._prev_seen_daily_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_hourly(data, trade=False)
            elif data.bar_type == self.daily_bar_type:
                self._advance_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance_hourly(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        bracket_hit = (
            is_long
            and self._stop_price > 0.0
            and self._take_profit_price > 0.0
            and (low <= self._stop_price or high >= self._take_profit_price)
        )
        if bracket_hit:
            self._stop_price = self._take_profit_price = 0.0
        risk_hit = in_position and (
            bracket_hit or self._risk_exit_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        buy, short_entry = signals
        if buy and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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

    def _advance_daily(self, bar: Bar) -> None:
        self._daily_closes.append(bar.close.as_double())
        self._daily_opens.append(bar.open.as_double())

    def _advance_hourly(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_hourly_close
        self._prev_hourly_close = close
        if not self._daily_closes or not self._daily_opens:
            return None

        prev_day_close = self._daily_closes[-1]
        prev_day_open = self._daily_opens[-1]
        prev_day_close_1 = self._prev_seen_daily_close
        self._prev_seen_daily_close = prev_day_close
        if prev_close is None or prev_day_close_1 is None:
            return None

        is_uptrend = close > prev_close
        is_downtrend = close < prev_close
        buy_condition = (
            prev_day_close > prev_day_open
            and prev_day_open > prev_day_close_1
            and is_uptrend
        )

        if not trade:
            return None

        if is_uptrend:
            body = prev_day_close - prev_day_open
            self._stop_price = prev_day_close - float(self.config.body_stop_factor) * body
            self._take_profit_price = prev_day_close + float(self.config.reward_risk_multiple) * (
                prev_day_close - self._stop_price
            )
        return buy_condition, is_downtrend

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        return self._advance_hourly(bar, trade=trade)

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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._prev_hourly_close = None
        self._daily_closes.clear()
        self._daily_opens.clear()
        self._prev_seen_daily_close = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
