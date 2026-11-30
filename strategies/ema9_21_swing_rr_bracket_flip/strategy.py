from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema9-21-swing-rr-bracket-flip"


class Ema921SwingRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    swing_lookback: PositiveInt = 5
    reward_risk_ratio: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema921SwingRrBracketFlip(Strategy):
    """EMA(9)/EMA(21) cross flip with swing stop and 1:3 RR bracket.

    FMZ index 5008 (移动平均交叉动态止盈止损策略). Pine uses ``ta.lowest(low, 5)``
    / ``ta.highest(high, 5)`` as stop and a 1:3 take-profit from entry; closes
    opposite leg before entry. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    ``trail_offset=0`` trailing is omitted.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The swing stop fixed at entry is the loss exit; a bracket
    breach closes reduce-only and is retried each bar until flat. A flip, or a same-bar
    re-entry after a bracket exit, closes first and defers the new entry (with brackets
    from the signal bar) until ``on_position_closed`` proves the account flat with no
    pending orders. A position without known brackets (restart/external) is closed
    through a latch (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    unknown-bracket exit latch.
    """

    def __init__(self, config: Ema921SwingRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        long_sig, short_sig, swing_low, swing_high = self._advance(bar, trade=True)
        unknown_brackets = in_position and self._stop_price <= 0.0
        if self._exit_pending or unknown_brackets:
            # Position without known brackets (restart/external): exit rather than hold it.
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        bracket_exit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if bracket_exit:
            # Brackets stay set, so an unfilled close is retried on the next bar.
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = is_short = False

        rr = float(self.config.reward_risk_ratio)
        if long_sig and swing_low is not None and not is_long:
            side = OrderSide.BUY
            stop = swing_low
            take_profit = close + rr * (close - swing_low)
        elif short_sig and swing_high is not None and not is_short:
            side = OrderSide.SELL
            stop = swing_high
            take_profit = close - rr * (swing_high - close)
        else:
            return
        if in_position:
            # Close the old position first; open only once actually flat.
            if not bracket_exit:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            self._deferred_entry = (side, close, stop, take_profit)
            return
        self._enter(side, close, stop, take_profit)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None, float | None]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow

        self._highs.append(high)
        self._lows.append(low)
        self._fast.update_raw(close)
        self._slow.update_raw(close)

        swing_low = min(self._lows) if len(self._lows) == self._lows.maxlen else None
        swing_high = max(self._highs) if len(self._highs) == self._highs.maxlen else None

        long_sig = short_sig = False
        if self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if trade and prev_fast is not None and prev_slow is not None:
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                short_sig = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return long_sig, short_sig, swing_low, swing_high

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if long:
            return high >= self._take_profit_price or low <= self._stop_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, stop, take_profit)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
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
        self._fast.reset()
        self._slow.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
