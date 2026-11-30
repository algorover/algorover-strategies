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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema21-55-prior-bar-rr-bracket"


class Ema2155PriorBarRrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 21
    slow_period: PositiveInt = 55
    risk_reward_ratio: PositiveFloat = 2.0
    risk_percent: PositiveFloat = 1.0
    stop_lookback: PositiveInt = 2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema2155PriorBarRrBracket(Strategy):
    """EMA(21/55) crossover with two-bar stop and RR take-profit bracket.

    FMZ index 5227 (自适应均线交叉动态头寸风险管理策略-Adaptive-EMA-Crossover-Dynamic-Position-Risk-Management-Strategy.md).
    Long on ``crossover(ema21, ema55)`` with stop at ``lowest(low,2)`` and target
    ``close + (close-stop)*RR``; short mirrors on ``crossunder``. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Pine risk-percent sizing (``risk_percent`` of capital lost at
    the stop distance) is kept as a ``strategy_size_multiplier`` <= 1 against the managed
    budget ``initial_capital x leverage x order_fraction``, so tight stops can no longer
    size above that budget. An opposite cross closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The prior-bar stop fixed at entry is the loss exit; a bracket breach,
    or a position without known brackets (restart/external), closes reduce-only and
    latches (cancel open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing with bounded risk multiplier,
    exit latch.
    """

    def __init__(self, config: Ema2155PriorBarRrBracketConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.risk_percent <= 100:
            raise ValueError("risk_percent must be between 0.01 and 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_period))
        self._slow = ExponentialMovingAverage(int(config.slow_period))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        lookback = int(config.stop_lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._pending_entry_side: OrderSide | None = None
        self._pending_signal_close: float | None = None
        self._pending_stop: float | None = None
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._clear_pending_entry()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_triggered(bar, is_long=is_long, is_short=is_short)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or (not long_sig and not short_sig):
            return

        side = OrderSide.BUY if long_sig else OrderSide.SELL
        signal_close = bar.close.as_double()
        stop = self._signal_stop(bar, side)
        if stop is None:
            return
        same_direction = (long_sig and is_long) or (short_sig and is_short)
        if same_direction:
            return
        if (long_sig and is_short) or (short_sig and is_long):
            self._pending_entry_side = side
            self._pending_signal_close = signal_close
            self._pending_stop = stop
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, signal_close, stop)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        signal_close = self._pending_signal_close
        stop = self._pending_stop
        self._clear_pending_entry()
        if side is None or signal_close is None or stop is None:
            return
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, signal_close, stop)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_pending_entry()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._stop_price = None
        self._target_price = None
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._lows.append(low)
        self._highs.append(high)
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and prev_fast is not None
            and prev_slow is not None
            and len(self._lows) >= int(self.config.stop_lookback)
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            long_sig = prev_fast <= prev_slow and fast_val > slow_val
            short_sig = prev_fast >= prev_slow and fast_val < slow_val
        if self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return long_sig, short_sig

    def _signal_stop(self, bar: Bar, side: OrderSide) -> float | None:
        if len(self._lows) < int(self.config.stop_lookback):
            return None
        if side == OrderSide.BUY:
            return min(self._lows)
        return max(self._highs)

    def _target_from(self, signal_close: float, stop: float, side: OrderSide) -> float:
        rr = float(self.config.risk_reward_ratio)
        if side == OrderSide.BUY:
            return signal_close + (signal_close - stop) * rr
        return signal_close - (stop - signal_close) * rr

    def _risk_exit_triggered(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._stop_price is None or self._target_price is None:
            # Position without known brackets (restart/external): exit rather than hold.
            return is_long or is_short
        low = bar.low.as_double()
        high = bar.high.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._target_price
        if is_short:
            return high >= self._stop_price or low <= self._target_price
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, signal_close: float, stop: float) -> None:
        if self.instrument is None or self._has_pending():
            return
        qty = self._qty(
            signal_close, strategy_size_multiplier=self._risk_size_multiplier(signal_close, stop),
        )
        if qty is None:
            return
        self._stop_price = stop
        self._target_price = self._target_from(signal_close, stop, side)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _risk_size_multiplier(self, price: float, stop: float) -> float:
        """Map Pine risk-percent sizing to a multiplier bounded by the managed budget.

        ``risk_percent`` of ``initial_capital`` is lost at the stop distance; the resulting
        notional is expressed relative to ``initial_capital x leverage x order_fraction`` and
        capped at 1. A zero stop distance uses the full budget (source fallback).
        """
        risk_distance = abs(price - stop)
        if risk_distance <= 0.0 or price <= 0.0:
            return 1.0
        risk_notional_fraction = float(self.config.risk_percent) / 100.0 * price / risk_distance
        budget_fraction = float(self.config.leverage) * float(self.config.order_fraction)
        return min(1.0, risk_notional_fraction / budget_fraction)

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                     "strategy_size_multiplier": strategy_size_multiplier,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _clear_pending_entry(self) -> None:
        self._pending_entry_side = None
        self._pending_signal_close = None
        self._pending_stop = None

    def on_stop(self) -> None:
        self._clear_pending_entry()
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._lows.clear()
        self._highs.clear()
        self._stop_price = None
        self._target_price = None
        self._clear_pending_entry()
        self._exit_pending = False
