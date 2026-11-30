from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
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


STRATEGY_SLUG = "ema-cross-5m-limit-trail"


class EmaCross5mLimitTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 20
    slow_ema_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.02
    long_limit_lookback: PositiveInt = 3
    short_limit_lookback: PositiveInt = 3
    start_trailing_after_pct: PositiveFloat = 0.01
    trail_behind_pct: PositiveFloat = 0.01
    use_ema_filter: bool = False
    ema_filter_length: PositiveInt = 300
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCross5mLimitTrail(Strategy):
    """Fast/slow EMA cross with limit entry and percent trailing bracket.

    FMZ index 3401 — 基于快慢EMA交叉的5分钟趋势追踪策略Trend-Following-5-Minute-EMA-Crossover-Strategy.md.
    Pine title / executable logic targets 5-minute bars → ``5-MINUTE-LAST-EXTERNAL``.
    Crossover opens long at ``ta.lowest(low, lookback)`` limit (filled when bar trades
    through limit); crossunder opens short at ``ta.highest(high, lookback)``. Exit via
    2% stop/take and trailing stop after 1% run-up (1% trail). Optional macro EMA
    filter default off.     Limit orders approximated on cross bar when range touches limit.

    Opening orders are market orders at the cross-bar close (the limit touch is only
    the entry condition) and go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot, sized at that close; entries happen
    only while flat with nothing pending, so no resting entry order is ever reserved.
    The stop/take/trail levels use the recorded signal-close entry; without one (e.g.
    after a restart) the entry is rebuilt from the actual average entry price, and a
    net position without a strategy position record is closed. Exits cancel open orders
    and latch reduce-only closing until flat with nothing pending.

    Changelog:
    - 2026-08-14: Trailing/bracket exits before pending-order gate; update
      ``_bars_in_trade`` before exit check so trailing matches Pine bar count.
    - 2026-09-26: Strategy Refactor V3 managed sizing, entry rebuild from the actual
      fill after restart and exit latch.
    """

    def __init__(self, config: EmaCross5mLimitTrailConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction of at least 0.001 and below 1")
        if not 0.0001 <= config.trail_behind_pct < 1.0:
            raise ValueError("trail_behind_pct must be a fraction of at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._filter = ExponentialMovingAverage(int(config.ema_filter_length))
        self._lows: deque[float] = deque(maxlen=int(config.long_limit_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.short_limit_lookback))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
        self._entry_price = 0.0
        self._bars_in_trade = 0
        self._run_extreme = 0.0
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
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        exit_hit = False
        if in_position and not self._exit_pending:
            if not self._restore_entry():
                # No strategy position record (e.g. after restart): exit rather than hold.
                exit_hit = True
            else:
                self._bars_in_trade += 1
                if is_long:
                    self._run_extreme = max(self._run_extreme, high)
                else:
                    self._run_extreme = min(self._run_extreme, low)
                exit_hit = self._exit_hit(close, high, low, is_long=is_long, is_short=is_short)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        long_cross, short_cross, fast_val, slow_val = signals

        if self._has_pending():
            return

        macro_ok_long = macro_ok_short = True
        if self.config.use_ema_filter and self._filter.initialized:
            filt = self._filter.value
            macro_ok_long = fast_val > filt and slow_val > filt
            macro_ok_short = fast_val < filt and slow_val < filt

        if not is_long and not is_short:
            if long_cross and macro_ok_long and len(self._lows) >= int(self.config.long_limit_lookback):
                limit_price = min(self._lows)
                if low <= limit_price:
                    self._enter(OrderSide.BUY, close)
            elif short_cross and macro_ok_short and len(self._highs) >= int(self.config.short_limit_lookback):
                limit_price = max(self._highs)
                if high >= limit_price:
                    self._enter(OrderSide.SELL, close)

    def _restore_entry(self) -> bool:
        """Keep the recorded entry, or rebuild it from the actual fill; False without a record."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        if self._entry_price > 0.0:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._entry_price = entry
        self._bars_in_trade = 0
        self._run_extreme = entry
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
        if self._has_pending():
            return True
        self._exit_pending = False
        self._reset_trade_state()
        return False

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2 = (high + low) / 2.0
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._filter.update_raw(hl2)
        self._lows.append(low)
        self._highs.append(high)
        if not self._fast.initialized or not self._slow.initialized:
            self._prev_close = close
            return None
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        fast_val = self._fast.value
        slow_val = self._slow.value
        long_cross = short_cross = False
        if trade and prev_fast is not None and prev_slow is not None:
            long_cross = prev_fast <= prev_slow and fast_val > slow_val
            short_cross = prev_fast >= prev_slow and fast_val < slow_val
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        self._prev_close = close
        if not trade:
            return None
        return long_cross, short_cross, fast_val, slow_val

    def _trail_stop(self, *, is_long: bool) -> float:
        entry = self._entry_price
        stop_pct = float(self.config.stop_loss_pct)
        trail_start = float(self.config.start_trailing_after_pct)
        trail_pct = float(self.config.trail_behind_pct)
        if is_long:
            base_stop = entry * (1.0 - stop_pct)
            start_level = entry * (1.0 + trail_start)
            if self._bars_in_trade > 0 and self._run_extreme > start_level:
                return self._run_extreme - (self._run_extreme * trail_pct)
            return base_stop
        base_stop = entry * (1.0 + stop_pct)
        start_level = entry * (1.0 - trail_start)
        if self._bars_in_trade > 0 and self._run_extreme < start_level:
            return self._run_extreme + (self._run_extreme * trail_pct)
        return base_stop

    def _take_profit(self, *, is_long: bool) -> float:
        entry = self._entry_price
        tp = float(self.config.take_profit_pct)
        return entry * (1.0 + tp) if is_long else entry * (1.0 - tp)

    def _exit_hit(self, close: float, high: float, low: float, *, is_long: bool, is_short: bool) -> bool:
        prev_close = self._prev_close
        if prev_close is None:
            return False
        if is_long:
            trail = self._trail_stop(is_long=True)
            tp = self._take_profit(is_long=True)
            crossed_trail = prev_close <= trail and close > trail
            return crossed_trail or close >= tp or low <= trail
        if is_short:
            trail = self._trail_stop(is_long=False)
            tp = self._take_profit(is_long=False)
            crossed_trail = prev_close >= trail and close < trail
            return crossed_trail or close <= tp or high >= trail
        return False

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
        self._entry_price = price
        self._bars_in_trade = 0
        self._run_extreme = price
        return True

    def _reset_trade_state(self) -> None:
        self._entry_price = 0.0
        self._bars_in_trade = 0
        self._run_extreme = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._fast.reset()
        self._slow.reset()
        self._filter.reset()
        self._lows.clear()
        self._highs.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_close = None
        self._reset_trade_state()
        self._exit_pending = False
