from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import floor

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import PositionClosed
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


NANOSECONDS_PER_DAY = 86_400_000_000_000
STRATEGY_SLUG = "dynamic-ema-trend-following"


def ema_next(previous: float | None, value: float, period: int) -> float:
    """Return the next Pine-compatible EMA value."""
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def crossover_signals(
    *,
    previous_fast: float | None,
    previous_slow: float | None,
    fast: float,
    slow: float,
    close: float,
    vwap: float,
    vwap_enabled: bool,
) -> tuple[bool, bool]:
    """Return ``(long, short)`` after applying the source VWAP confirmation."""
    if previous_fast is None or previous_slow is None:
        return False, False
    crossed_up = previous_fast <= previous_slow and fast > slow
    crossed_down = previous_fast >= previous_slow and fast < slow
    return (
        crossed_up and (not vwap_enabled or close > vwap),
        crossed_down and (not vwap_enabled or close < vwap),
    )


def size_multiplier(contracts: int, contract_size_max: int) -> float:
    """Map the source contract count to a bounded managed multiplier in [0, 1]."""
    if contract_size_max <= 0:
        return 0.0
    return max(0.0, min(1.0, contracts / contract_size_max))


def contract_quantity(
    *,
    risk_per_trade: float,
    atr: float,
    contract_size_max: int,
    short: bool,
) -> int:
    """Return the source contract count, including the 75 percent short adjustment."""
    if atr <= 0.0:
        return 0
    long_quantity = min(contract_size_max, floor(risk_per_trade / (atr * 2.0 * 5.0)))
    return min(floor(long_quantity * 0.75), contract_size_max) if short else long_quantity


@dataclass
class _ExitPlan:
    side: OrderSide
    stop: float
    target: float
    trail_activation: float
    trail_offset: float
    trailing_stop: float | None = None


def update_exit_plan(
    plan: _ExitPlan,
    *,
    high: float,
    low: float,
) -> tuple[_ExitPlan, bool]:
    """Update the bar-based trailing stop and return ``(plan, should_exit)``."""
    if plan.side == OrderSide.BUY:
        if high >= plan.trail_activation:
            candidate = high - plan.trail_offset
            plan.trailing_stop = max(plan.trailing_stop or candidate, candidate)
        active_stop = max(plan.stop, plan.trailing_stop or plan.stop)
        return plan, low <= active_stop or high >= plan.target

    if low <= plan.trail_activation:
        candidate = low + plan.trail_offset
        plan.trailing_stop = min(plan.trailing_stop or candidate, candidate)
    active_stop = min(plan.stop, plan.trailing_stop or plan.stop)
    return plan, high >= active_stop or low <= plan.target


class DynamicEmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dynamic EMA trend-following strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    risk_per_trade: PositiveFloat = 1500.0
    profit_target: PositiveFloat = 3000.0
    max_weekly_loss: PositiveFloat = 7500.0
    ema_short: PositiveInt = 9
    ema_long: PositiveInt = 21
    vwap_enabled: bool = True
    contract_size_max: PositiveInt = 50
    atr_length: PositiveInt = 14
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3753
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class DynamicEmaTrendFollowing(Strategy):
    """Trade EMA crossovers confirmed by daily VWAP with ATR exits.

    The source variable named ``max_weekly_loss`` compares cumulative strategy
    net profit, so this port intentionally does not reset it each week. The
    source ``profit_target`` input is retained even though its Pine code never
    uses it. Break-even conditions compare close against a threshold derived
    from the same close and therefore cannot become true; no extra exit is
    introduced here. Exit touches are evaluated from completed bar OHLC data.

    Managed runtime: ``order_fraction`` is the notional of the source
    ``contract_size_max`` contracts; the source ATR contract count becomes a
    bounded ``strategy_size_multiplier`` (count / contract_size_max). Every
    opening passes ``capital_fraction_decision`` with the Runtime exposure
    snapshot. Reversals close reduce-only first and open only once flat with no
    pending orders. Exits latch a reduce-only close until actually flat.
    """

    def __init__(self, config: DynamicEmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._true_ranges: list[float] = []
        self._vwap_session: int | None = None
        self._vwap_price_volume = 0.0
        self._vwap_volume = 0.0
        self._exit_plan: _ExitPlan | None = None
        self._realized_net_profit = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        if self.config.ema_short >= self.config.ema_long:
            self.log.error("Short EMA period must be less than long EMA period")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_signal, short_signal = self._update_indicators(bar)

        has_position = self._has_position()
        if self._exit_pending:
            self._latch_exit(has_position)
            return
        if has_position:
            if self._exit_plan is None:
                # No known ATR stop for this position: fail closed.
                self._latch_exit(has_position)
                return
            self._exit_plan, should_exit = update_exit_plan(
                self._exit_plan,
                high=high,
                low=low,
            )
            if should_exit:
                self._latch_exit(has_position)
                return

        if self._has_pending():
            return
        if self._realized_net_profit < -float(self.config.max_weekly_loss):
            self._pending_entry = None
            if has_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not has_position and self._pending_entry is not None and not long_signal and not short_signal:
            # The reversal close filled while another order was still pending.
            side, entry_close, entry_atr = self._pending_entry
            self._pending_entry = None
            self._enter(side, entry_close, entry_atr)
            return
        if self._atr is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_signal and not is_long:
            self._reverse_and_enter(OrderSide.BUY, close, self._atr, is_short)
        elif short_signal and not is_short:
            self._reverse_and_enter(OrderSide.SELL, close, self._atr, is_long)

    def _latch_exit(self, has_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _update_indicators(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicator state and return the current directional signals."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        previous_fast = self._ema_fast
        previous_slow = self._ema_slow
        self._ema_fast = ema_next(self._ema_fast, close, int(self.config.ema_short))
        self._ema_slow = ema_next(self._ema_slow, close, int(self.config.ema_long))
        self._update_atr(high=high, low=low, close=close)
        vwap = self._update_vwap(bar.ts_event, close, volume)
        return crossover_signals(
            previous_fast=previous_fast,
            previous_slow=previous_slow,
            fast=self._ema_fast,
            slow=self._ema_slow,
            close=close,
            vwap=vwap,
            vwap_enabled=self.config.vwap_enabled,
        )

    def _update_atr(self, *, high: float, low: float, close: float) -> None:
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        self._previous_close = close

        period = int(self.config.atr_length)
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == period:
                self._atr = sum(self._true_ranges) / period
            return
        self._atr = (self._atr * (period - 1) + true_range) / period

    def _update_vwap(self, ts_event: int, close: float, volume: float) -> float:
        session = ts_event // NANOSECONDS_PER_DAY
        if session != self._vwap_session:
            self._vwap_session = session
            self._vwap_price_volume = 0.0
            self._vwap_volume = 0.0
        self._vwap_price_volume += close * volume
        self._vwap_volume += volume
        return close if self._vwap_volume <= 0.0 else self._vwap_price_volume / self._vwap_volume

    def _reverse_and_enter(
        self,
        side: OrderSide,
        close: float,
        atr: float,
        has_opposite_position: bool,
    ) -> None:
        short = side == OrderSide.SELL
        quantity_value = contract_quantity(
            risk_per_trade=float(self.config.risk_per_trade),
            atr=atr,
            contract_size_max=int(self.config.contract_size_max),
            short=short,
        )
        if quantity_value <= 0:
            return
        if has_opposite_position:
            # Close reduce-only first; the new side opens only once flat.
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_entry = (side, close, atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_entry = None
        self._enter(side, close, atr)

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        """Submit one managed opening sized from the source ATR contract count."""
        short = side == OrderSide.SELL
        contracts = contract_quantity(
            risk_per_trade=float(self.config.risk_per_trade),
            atr=atr,
            contract_size_max=int(self.config.contract_size_max),
            short=short,
        )
        multiplier = size_multiplier(contracts, int(self.config.contract_size_max))
        if multiplier <= 0.0:
            return
        quantity = self._quantity(close, multiplier)
        if quantity is None:
            return

        stop_distance = atr * (1.5 if short else 2.0)
        reward_multiple = 2.0 if short else 3.0
        trail_distance = atr * (1.0 if short else 1.5)
        self._exit_plan = _ExitPlan(
            side=side,
            stop=close + stop_distance if short else close - stop_distance,
            target=close - stop_distance * reward_multiple if short else close + stop_distance * reward_multiple,
            trail_activation=close - trail_distance if short else close + trail_distance,
            trail_offset=atr * 0.5,
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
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
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(self.config.instrument_id) or self.portfolio.is_net_short(
            self.config.instrument_id
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_position_closed(self, event: PositionClosed) -> None:
        self._realized_net_profit += event.realized_pnl.as_double()
        self._exit_plan = None
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._has_position() or self._has_pending():
            return
        if self._realized_net_profit < -float(self.config.max_weekly_loss):
            self._pending_entry = None
            return
        self._pending_entry = None
        side, close, atr = pending
        self._enter(side, close, atr)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._pending_entry = None
        self._ema_fast = None
        self._ema_slow = None
        self._previous_close = None
        self._atr = None
        self._true_ranges.clear()
        self._vwap_session = None
        self._vwap_price_volume = 0.0
        self._vwap_volume = 0.0
        self._exit_plan = None
        self._realized_net_profit = 0.0
