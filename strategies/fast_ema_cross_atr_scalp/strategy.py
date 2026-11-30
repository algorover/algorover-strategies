from __future__ import annotations

from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fast-ema-cross-atr-scalp"


class FastEmaCrossAtrScalpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 3
    slow_ema_period: PositiveInt = 8
    atr_length: PositiveInt = 10
    risk_reward_ratio: PositiveFloat = 1.2
    trail_atr_multiplier: PositiveFloat = 1.0
    trail_points_atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FastEmaCrossAtrScalp(Strategy):
    """Fast/slow EMA cross flips with ATR bracket and ratcheting trail stop.

    FMZ index 3067 (基于动态波动率的高频指数均线交叉量化策略-Dynamic-Volatility-Driven-High-Frequency-EMA-Crossover-Quantitative-Strategy.md).
    Executable Pine: EMA(3)/EMA(8) cross entries; fixed-contract sizing (managed ``order_fraction`` here);
    stop/limit from 1×ATR risk and 1.2 RR; trailing offset 1×ATR ratcheted each bar. Marketing text
    cites 1m/5m but backtest header ``period: 1d`` → ``1-DAY-LAST-EXTERNAL`` (no request.security).
    Dynamic position sizing branch omitted (Pine default false).

    Changelog:
    - 2026-08-13: arm trailing only after ``trail_points=atr*1.5`` favorable move (Pine parity).

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    flip closes reduce-only first and opens the new side, arming its ATR
    bracket, only once the strategy is flat with no working orders (dropped at
    the next bar). The existing entry-anchored ATR stop/target and ratcheting
    trail are kept as the loss exit; a hit cancels orders and latches reduce-only
    closes until actually flat. A position found without recorded bracket levels
    (e.g. after a restart) has them rebuilt from its average fill and current ATR,
    or is closed when ATR is not yet available.
    """

    def __init__(self, config: FastEmaCrossAtrScalpConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.trail_atr_multiplier < 0.01:
            raise ValueError("trail_atr_multiplier must be at least 0.01")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_period))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
        self._trail_armed = False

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

        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if not self._exit_pending and (is_long or is_short) and (
            self._stop_price <= 0.0 or self._take_profit_price <= 0.0
        ):
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None or not self._atr.initialized:
                self._exit_pending = True
            else:
                self._set_brackets(average, long=is_long)
        if not self._exit_pending and (is_long or is_short):
            if not self._trail_armed and self._atr.initialized and self._entry_price > 0.0:
                trail_points = float(self._atr.value) * float(
                    self.config.trail_points_atr_multiplier
                )
                if is_long and high >= self._entry_price + trail_points:
                    self._trail_armed = True
                elif is_short and low <= self._entry_price - trail_points:
                    self._trail_armed = True
            if self._trail_armed:
                self._refresh_trail(close)
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._exit_pending = True

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending() or not self._atr.initialized:
            return

        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _set_brackets(self, price: float, *, long: bool) -> None:
        risk = float(self._atr.value)
        reward = risk * float(self.config.risk_reward_ratio)
        trail_offset = risk * float(self.config.trail_atr_multiplier)
        self._entry_price = price
        self._trail_armed = False
        if long:
            self._stop_price = price - trail_offset
            self._take_profit_price = price + reward
        else:
            self._stop_price = price + trail_offset
            self._take_profit_price = price - reward

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.handle_bar(bar)

        long_sig = short_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if prev_fast is not None and prev_slow is not None:
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                short_sig = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        elif self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return long_sig, short_sig

    def _refresh_trail(self, close: float) -> None:
        if not self._atr.initialized or self._stop_price <= 0.0:
            return
        offset = float(self._atr.value) * float(self.config.trail_atr_multiplier)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._stop_price = max(self._stop_price, close - offset)
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._stop_price = min(self._stop_price, close + offset)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
        self._trail_armed = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._clear_brackets()
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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
        self._set_brackets(price, long=side == OrderSide.BUY)

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
        self._trail_armed = False
        self._pending_reversal = None
        self._exit_pending = False
