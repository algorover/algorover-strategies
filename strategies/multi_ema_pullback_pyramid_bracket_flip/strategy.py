from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-pullback-pyramid-bracket-flip"


@dataclass
class _VirtualLeg:
    entry_price: float
    stop_price: float
    tp_price: float
    quantity: float
    tp_half_done: bool = False
    closed: bool = False


class MultiEmaPullbackPyramidBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 12
    ema_mid_length: PositiveInt = 144
    ema_slow_length: PositiveInt = 169
    ema_trend_a_length: PositiveInt = 376
    ema_trend_b_length: PositiveInt = 576
    stop_lookback: PositiveInt = 12
    pullback_window: PositiveInt = 12
    min_bars_between_legs: PositiveInt = 50
    max_pyramid_legs: PositiveInt = 5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.06
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.35


class MultiEmaPullbackPyramidBracketFlip(Strategy):
    """Five-EMA stack pullback pyramid with symmetric bracket legs.

    FMZ index 4223 (多重均线追踪策略与动态仓位管理系统-Multi-EMA-Trend-Following-Strategy-with-Dynamic-Position-Management-System.md).
    Long when EMA12>144>169>376>576 stack, low crosses below EMA144, close above EMA169 within 12 bars,
    and close above EMA12. Up to five pyramid legs; legs 3-5 require 50-bar spacing. Each leg stops at
    ``lowest(12)`` and takes 50% profit at symmetric target ``2*entry-stop``. Flat all on EMA12/144 cross
    against position. Short side mirrored. Pine input defaults use EMA376/576 (not narrative 576/676).
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. NETTING maps separate Pine order ids to virtual legs.

    Changelog 2026-09-26: Strategy Refactor V3. Each leg (at most
    ``max_pyramid_legs`` active, as in the source) is one ``order_fraction``
    leg sized by the shared managed capital-fraction decision with the Runtime
    exposure snapshot, which counts open legs and reserved opening orders. Leg
    take-profit halves and stops sell the leg's own recorded quantity (bounded
    by the actual position) reduce-only, instead of a fraction of the whole
    position. When every leg is stopped, or a position has no recorded legs
    (e.g. after a restart), open orders are cancelled and reduce-only closes
    latch until flat. Reversals close reduce-only first and open only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: MultiEmaPullbackPyramidBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_pyramid_legs) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x max_pyramid_legs exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_mid = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._ema_trend_a = ExponentialMovingAverage(int(config.ema_trend_a_length))
        self._ema_trend_b = ExponentialMovingAverage(int(config.ema_trend_b_length))
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._bar_index = 0
        self._pullback_bar_long: int | None = None
        self._pullback_bar_short: int | None = None
        self._long_legs: list[_VirtualLeg] = []
        self._short_legs: list[_VirtualLeg] = []
        self._last_long_entry_bar = -10_000
        self._last_short_entry_bar = -10_000
        self._side: str | None = None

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        elif (is_long or is_short) and not self._has_pending() and not self._legs_match(is_long):
            # A position without recorded legs (e.g. after a restart) has no stop: close it.
            self._latch_exit(True)
            return
        elif not (is_long or is_short) and self._side is not None and not self._has_pending():
            # Flat with nothing pending: recorded legs never filled or were closed.
            self._long_legs.clear()
            self._short_legs.clear()
            self._side = None
        if state["close_all_long"] and self._side == "long":
            self.close_all_positions(trade_id, reduce_only=True)
            self._long_legs.clear()
            self._side = None
        elif state["close_all_short"] and self._side == "short":
            self.close_all_positions(trade_id, reduce_only=True)
            self._short_legs.clear()
            self._side = None
        if self._side == "long":
            if self._manage_legs(self._long_legs, high, low, is_long=True):
                return
        elif self._side == "short":
            if self._manage_legs(self._short_legs, high, low, is_long=False):
                return
        if self._has_pending():
            return
        if state["long_entry"] and self._can_add_leg(self._long_legs, self._last_long_entry_bar):
            stop = min(self._lows) if self._lows else low
            if self._side == "short" or is_short:
                self._reverse(OrderSide.BUY, close, stop)
                return
            self._open_leg(OrderSide.BUY, close, stop)
        elif state["short_entry"] and self._can_add_leg(self._short_legs, self._last_short_entry_bar):
            stop = max(self._highs) if self._highs else high
            if self._side == "long" or is_long:
                self._reverse(OrderSide.SELL, close, stop)
                return
            self._open_leg(OrderSide.SELL, close, stop)

    def _legs_match(self, is_long: bool) -> bool:
        legs = self._long_legs if is_long else self._short_legs
        expected = "long" if is_long else "short"
        return self._side == expected and any(not leg.closed for leg in legs)

    def _open_leg(self, side: OrderSide, close: float, stop: float) -> bool:
        """Submit one managed-size leg with its source bracket (stop, 2*entry-stop)."""
        quantity = self._qty(close)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        leg = _VirtualLeg(close, stop, 2.0 * close - stop, float(quantity))
        if side == OrderSide.BUY:
            self._long_legs.append(leg)
            self._side = "long"
            self._last_long_entry_bar = self._bar_index
        else:
            self._short_legs.append(leg)
            self._side = "short"
            self._last_short_entry_bar = self._bar_index
        return True

    def _reverse(self, side: OrderSide, close: float, stop: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._long_legs.clear()
        self._short_legs.clear()
        self._side = None
        self._deferred_entry = (side, close, stop)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, stop = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._open_leg(side, close, stop)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._long_legs.clear()
        self._short_legs.clear()
        self._side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _can_add_leg(self, legs: list[_VirtualLeg], last_entry_bar: int) -> bool:
        active = [leg for leg in legs if not leg.closed]
        count = len(active)
        if count >= int(self.config.max_pyramid_legs):
            return False
        if count >= 2 and self._bar_index - last_entry_bar < int(self.config.min_bars_between_legs):
            return False
        return True

    def _manage_legs(self, legs: list[_VirtualLeg], high: float, low: float, *, is_long: bool) -> bool:
        """Apply each leg's half take-profit and stop; returns True when every leg is stopped."""
        for leg in legs:
            if leg.closed:
                continue
            if is_long:
                if not leg.tp_half_done and high >= leg.tp_price:
                    self._reduce(leg.quantity * 0.5, is_long=True)
                    leg.tp_half_done = True
                if low <= leg.stop_price:
                    remaining = leg.quantity * (0.5 if leg.tp_half_done else 1.0)
                    if remaining > 0.0:
                        self._reduce(remaining, is_long=True)
                    leg.closed = True
            else:
                if not leg.tp_half_done and low <= leg.tp_price:
                    self._reduce(leg.quantity * 0.5, is_long=False)
                    leg.tp_half_done = True
                if high >= leg.stop_price:
                    remaining = leg.quantity * (0.5 if leg.tp_half_done else 1.0)
                    if remaining > 0.0:
                        self._reduce(remaining, is_long=False)
                    leg.closed = True
        active = [leg for leg in legs if not leg.closed]
        if not active and legs:
            self._latch_exit(True)
            return True
        return False

    def _reduce(self, quantity: float, *, is_long: bool) -> None:
        """Reduce-only market order for a leg quantity bounded by the actual position."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        pos = positions[0]
        qty = float(pos.quantity)
        if qty <= 0.0:
            return
        reduce_qty = min(quantity, qty)
        assert self.instrument is not None
        try:
            order_qty = self.instrument.make_qty(reduce_qty, round_down=True)
        except ValueError:
            return
        if order_qty.as_double() <= 0.0:
            return
        side = OrderSide.SELL if is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=order_qty,
                reduce_only=True,
            ),
        )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        prev_low = self._prev_low
        prev_high = self._prev_high
        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        self._ema_trend_a.update_raw(close)
        self._ema_trend_b.update_raw(close)
        self._lows.append(low)
        self._highs.append(high)
        self._bar_index += 1
        if not all(
            e.initialized
            for e in (
                self._ema_fast,
                self._ema_mid,
                self._ema_slow,
                self._ema_trend_a,
                self._ema_trend_b,
            )
        ):
            self._prev_low = low
            self._prev_high = high
            return None
        e12 = float(self._ema_fast.value)
        e144 = float(self._ema_mid.value)
        e169 = float(self._ema_slow.value)
        e576 = float(self._ema_trend_a.value)
        e676 = float(self._ema_trend_b.value)
        long_trend = e12 > e144 > e169 > e576 > e676
        short_trend = e12 < e144 < e169 < e576 < e676
        if prev_low is not None and low < e144 and prev_low > e144:
            self._pullback_bar_long = self._bar_index
        if prev_high is not None and high > e144 and prev_high < e144:
            self._pullback_bar_short = self._bar_index
        pullback_recent_long = (
            self._pullback_bar_long is not None
            and self._bar_index - self._pullback_bar_long < int(self.config.pullback_window)
        )
        pullback_recent_short = (
            self._pullback_bar_short is not None
            and self._bar_index - self._pullback_bar_short < int(self.config.pullback_window)
        )
        long_entry = short_entry = close_all_long = close_all_short = False
        if trade:
            long_entry = (
                long_trend
                and pullback_recent_long
                and close > e169
                and close > e12
            )
            short_entry = (
                short_trend
                and pullback_recent_short
                and close < e169
                and close < e12
            )
            if self._side == "long" and e12 < e144:
                close_all_long = True
            if self._side == "short" and e12 > e144:
                close_all_short = True
        self._prev_low = low
        self._prev_high = high
        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "short_entry": short_entry,
            "close_all_long": close_all_long,
            "close_all_short": close_all_short,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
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
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._ema_trend_a.reset()
        self._ema_trend_b.reset()
        self._lows.clear()
        self._highs.clear()
        self._prev_low = None
        self._prev_high = None
        self._bar_index = 0
        self._pullback_bar_long = None
        self._pullback_bar_short = None
        self._long_legs.clear()
        self._short_legs.clear()
        self._last_long_entry_bar = -10_000
        self._last_short_entry_bar = -10_000
        self._side = None
        self._exit_pending = False
        self._deferred_entry = None
