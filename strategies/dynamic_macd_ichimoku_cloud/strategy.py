"""FMZ MACD and Ichimoku Cloud strategy using completed hourly bars."""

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


STRATEGY_SLUG = "dynamic-macd-ichimoku-cloud"


def _tick_stop_breached(
    avg_entry: float | None, high: float, low: float, stop_distance: float, *, is_long: bool,
) -> bool:
    """Bar-level check of the source tick stop from the actual average fill.

    An unknown entry price fails closed. A tiny tolerance keeps an exact touch inclusive.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    tolerance = abs(avg_entry) * 1e-12
    if is_long:
        return low <= avg_entry - stop_distance + tolerance
    return high >= avg_entry + stop_distance - tolerance


def evaluate_signal(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    close: float,
    tenkan: float,
    kijun: float,
    span_a: float,
    span_b: float,
    displaced_tenkan: float,
) -> str | None:
    """Return the source entry direction from fully initialized values."""
    crossed_above = previous_macd <= previous_signal and macd > signal
    crossed_below = previous_macd >= previous_signal and macd < signal
    if crossed_above and close > span_a and close > span_b and tenkan > kijun:
        return "LONG"
    if (
        crossed_below
        and close < span_a
        and close < span_b
        and tenkan < kijun
        and displaced_tenkan < min(span_a, span_b)
    ):
        return "SHORT"
    return None


class _Ema:
    """Calculate Pine-style EMA values seeded from the first observation."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        """Add one value and return the current recursive EMA."""
        if self._value is None:
            self._value = value
            return self._value
        alpha = 2.0 / (self._period + 1.0)
        self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value


class _Macd:
    """Maintain the source MACD and signal series."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._signal = _Ema(signal)

    def update(self, close: float) -> tuple[float, float] | None:
        """Return the current MACD and signal pair."""
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        assert fast is not None and slow is not None
        macd = fast - slow
        signal = self._signal.update(macd)
        assert signal is not None
        return macd, signal


class _DonchianMidpoint:
    """Maintain a high-low window and return its midpoint when ready."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._period = period

    def update(self, high: float, low: float) -> float | None:
        """Add one completed bar and return the current midpoint."""
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


class DynamicMacdIchimokuCloudStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    tenkan_length: PositiveInt = 9
    kijun_length: PositiveInt = 26
    senkou_length: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_ticks: PositiveFloat = 5.0
    take_profit_ticks: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.006113
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0074


class DynamicMacdIchimokuCloudStrategy(Strategy):
    """Trade MACD crossovers confirmed by the unshifted Ichimoku cloud.

    Pine's ``loss`` and ``profit`` arguments are tick distances, despite the
    source variable names referring to percentages. Exit prices are therefore
    derived from the actual entry fill and the instrument price increment.

    Managed runtime: every opening order is sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. A reversal cancels the resting exits, closes
    the open side reduce-only and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The resting reduce-only stop is
    backed by a completed-bar check of the same tick stop from the actual average fill,
    which latches a reduce-only exit until flat.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_quantity``; close-then-open reversal; bar-level stop backstop and exit latch.
    """

    def __init__(self, config: DynamicMacdIchimokuCloudStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must not exceed 1")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if float(config.stop_loss_ticks) < 1.0:
            raise ValueError("stop_loss_ticks must be at least 1")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._entry_order_ids: set = set()
        self._exit_order_ids: set = set()
        self._reset_indicators()

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        direction = self._update_signal(bar)
        blocked, is_long, is_short = self._guard(bar)
        if blocked or direction is None or self._entry_order_ids:
            return
        close = bar.close.as_double()
        if direction == "LONG" and not is_long:
            self._route(OrderSide.BUY, close, in_position=is_short)
        elif direction == "SHORT" and not is_short:
            self._route(OrderSide.SELL, close, in_position=is_long)

    def _route(self, side: OrderSide, close: float, *, in_position: bool) -> None:
        """Enter when flat; for an opposite side close reduce-only first and defer the entry."""
        self._cancel_exit_orders()
        if in_position:
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _guard(self, bar: Bar) -> tuple[bool, bool, bool]:
        """Run the stop backstop/latch path. Returns (blocked, is_long, is_short)."""
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_required(bar, is_long=is_long)):
            if self._latch_exit(in_position):
                return True, is_long, is_short
            return False, False, False
        return False, is_long, is_short

    def _stop_required(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        distance = float(self.config.stop_loss_ticks) * self.instrument.price_increment.as_double()
        return _tick_stop_breached(
            avg, bar.high.as_double(), bar.low.as_double(), distance, is_long=is_long,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is placed on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._exit_order_ids.clear()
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the old side is closed and nothing is pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _forget_order(self, event) -> None:
        self._entry_order_ids.discard(event.client_order_id)
        self._exit_order_ids.discard(event.client_order_id)

    def on_order_rejected(self, event) -> None:
        self._forget_order(event)

    def on_order_denied(self, event) -> None:
        self._forget_order(event)

    def on_order_canceled(self, event) -> None:
        self._forget_order(event)

    def on_order_expired(self, event) -> None:
        self._forget_order(event)

    def on_order_filled(self, event) -> None:
        client_order_id = event.client_order_id
        if client_order_id in self._entry_order_ids:
            self._entry_order_ids.discard(client_order_id)
            self._submit_exit_orders(
                entry_side=event.order_side,
                entry_price=event.last_px.as_double(),
                quantity=event.last_qty,
            )
        elif client_order_id in self._exit_order_ids:
            self._exit_order_ids.discard(client_order_id)
            self._cancel_exit_orders()

    def _update_signal(self, bar: Bar) -> str | None:
        """Update all source series and return a confirmed crossover signal."""
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        macd_pair = self._macd.update(close)
        tenkan = self._tenkan.update(high, low)
        kijun = self._kijun.update(high, low)
        span_b = self._span_b.update(high, low)
        if tenkan is not None:
            self._tenkan_history.append(tenkan)
        if (
            macd_pair is None
            or tenkan is None
            or kijun is None
            or span_b is None
            or len(self._tenkan_history) <= self.config.displacement
        ):
            return None
        macd, signal = macd_pair
        previous = self._previous_macd_pair
        self._previous_macd_pair = macd_pair
        if previous is None:
            return None
        span_a = (tenkan + kijun) / 2.0
        return evaluate_signal(
            previous_macd=previous[0],
            previous_signal=previous[1],
            macd=macd,
            signal=signal,
            close=close,
            tenkan=tenkan,
            kijun=kijun,
            span_a=span_a,
            span_b=span_b,
            displaced_tenkan=self._tenkan_history[0],
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size market entry."""
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(self.instrument.id, side, quantity)
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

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

    def _submit_exit_orders(self, *, entry_side, entry_price: float, quantity) -> None:
        """Submit reduce-only stop and target orders from an actual entry fill."""
        assert self.instrument is not None
        tick = self.instrument.price_increment.as_double()
        if entry_side == OrderSide.BUY:
            exit_side = OrderSide.SELL
            stop_price = entry_price - float(self.config.stop_loss_ticks) * tick
            target_price = entry_price + float(self.config.take_profit_ticks) * tick
        else:
            exit_side = OrderSide.BUY
            stop_price = entry_price + float(self.config.stop_loss_ticks) * tick
            target_price = entry_price - float(self.config.take_profit_ticks) * tick
        stop = self.order_factory.stop_market(
            self.instrument.id,
            exit_side,
            quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        target = self.order_factory.limit(
            self.instrument.id,
            exit_side,
            quantity,
            price=self.instrument.make_price(target_price),
            reduce_only=True,
        )
        self._exit_order_ids.update((stop.client_order_id, target.client_order_id))
        self.submit_order(stop)
        self.submit_order(target)

    def _cancel_exit_orders(self) -> None:
        """Cancel any active sibling exits and clear their tracked identifiers."""
        for client_order_id in tuple(self._exit_order_ids):
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)
        self._exit_order_ids.clear()

    def _reset_indicators(self) -> None:
        """Recreate all rolling state from the configured source periods."""
        self._macd = _Macd(
            self.config.fast_length,
            self.config.slow_length,
            self.config.signal_length,
        )
        self._tenkan = _DonchianMidpoint(self.config.tenkan_length)
        self._kijun = _DonchianMidpoint(self.config.kijun_length)
        self._span_b = _DonchianMidpoint(self.config.senkou_length)
        self._tenkan_history: deque[float] = deque(
            maxlen=self.config.displacement + 1
        )
        self._previous_macd_pair: tuple[float, float] | None = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._entry_order_ids.clear()
        self._exit_order_ids.clear()
        self._reset_indicators()
