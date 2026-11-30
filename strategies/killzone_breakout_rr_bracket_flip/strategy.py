from __future__ import annotations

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


STRATEGY_SLUG = "killzone-breakout-rr-bracket-flip"


class KillzoneBreakoutRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    london_start_hour: PositiveInt = 2
    london_end_hour: PositiveInt = 5
    us_start_hour: PositiveInt = 8
    us_end_hour: PositiveInt = 11
    lookback_period: PositiveInt = 3
    risk_reward_ratio: PositiveFloat = 1.0
    tick_buffer_mult: PositiveInt = 10
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class KillzoneBreakoutRrBracketFlip(Strategy):
    """London/US kill-zone breakout with risk-reward brackets.

    FMZ index 5769 (高频量化会话交易策略基于突破信号的自适应动态仓位管理系统-
    High-Frequency-Quantitative-Session-Trading-Strategy-Adaptive-Dynamic-Position-
    Management-System-Based-on-Breakout-Signals.md). Pine: long when ``close > open
    and close > high[1]`` inside London (2–5 UTC) or US (8–11 UTC) sessions; short
    when ``close < open and close < low[1]``; bracket stop at bar extreme ±10 ticks
    and take-profit at ``entry + (entry - stop) * risk_reward_ratio``. Pine uses
    buy-stop/sell-stop at lookback highs/lows; ported as market entry on signal with
    bracket from signal bar. Source ``period: 1d`` but ``hour(time)`` kill zones
    never fire on UTC-midnight daily bars → ``1-HOUR-LAST-EXTERNAL``. Managed
    capital-fraction sizing replaces Pine equity-risk sizing. 2026-08-21 review: entry-direction/TF/_advance
    tuple/_qty/RSI/HMA checks pass; no REAL_BUG.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. A signal against an
    open position closes it reduce-only first and opens only in ``on_position_closed``
    once flat with nothing pending. Bracket exits latch: cancel open orders and keep
    closing reduce-only until flat with nothing pending, with no entry on that path. An
    open position without bracket state (for example after a restart) is closed, since
    the signal-bar extreme that defines the stop cannot be reconstructed.
    """

    def __init__(self, config: KillzoneBreakoutRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif in_position:
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                # No bracket state (restart): exit rather than hold unprotected.
                self._latch_exit(True)
                return
            if is_long and (low <= self._stop_price or high >= self._take_profit_price):
                self._latch_exit(True)
                return
            if is_short and (high >= self._stop_price or low <= self._take_profit_price):
                self._latch_exit(True)
                return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        tick_buf = float(self.instrument.price_increment) * float(self.config.tick_buffer_mult)
        rr = float(self.config.risk_reward_ratio)
        if long_sig and not is_long:
            stop = low - tick_buf
            target = close + (close - stop) * rr
            if is_short:
                self._flip(OrderSide.BUY, close, stop, target)
            else:
                self._open(OrderSide.BUY, close, stop, target)
        elif short_sig and not is_short:
            stop = high + tick_buf
            target = close - (stop - close) * rr
            if is_long:
                self._flip(OrderSide.SELL, close, stop, target)
            else:
                self._open(OrderSide.SELL, close, stop, target)

    def _open(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop
            self._take_profit_price = target

    def _flip(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._flatten()
        self._deferred_entry = (side, price, stop, target)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, target = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop, target)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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

    def _in_kill_zone(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc)
        hour = dt.hour
        london = int(self.config.london_start_hour) <= hour < int(self.config.london_end_hour)
        us = int(self.config.us_start_hour) <= hour < int(self.config.us_end_hour)
        return london or us

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        self._prev_high = high
        self._prev_low = low
        if prev_high is None or prev_low is None:
            return False, False
        if not trade:
            return False, False
        in_zone = self._in_kill_zone(bar)
        long_sig = close > open_ and close > prev_high and in_zone
        short_sig = close < open_ and close < prev_low and in_zone
        return long_sig, short_sig

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_high = None
        self._prev_low = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
