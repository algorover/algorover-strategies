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


STRATEGY_SLUG = "dual-direction-trend-tracking-renko"


class _WilderAtr:
    """Calculate Pine-style ATR using Wilder's moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._true_ranges: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self._value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return the current ATR, or None until its initial window is ready."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if self._value is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) < self.period:
                return None
            self._value = sum(self._true_ranges) / self.period
        else:
            self._value = (
                self._value * (self.period - 1) + true_range
            ) / self.period
        return self._value

    def reset(self) -> None:
        self._true_ranges.clear()
        self._previous_close = None
        self._value = None


class _SupertrendReversalSignal:
    """Reproduce the recursive bands and reversal signals from the FMZ source."""

    def __init__(self, factor: float, period: int) -> None:
        self.factor = factor
        self._atr = _WilderAtr(period)
        self._previous_close: float | None = None
        self._trend_up: float | None = None
        self._trend_down: float | None = None
        self._trend = 0

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        """Return long and short reversal flags in source execution order."""
        atr = self._atr.update(high, low, close)
        if atr is None:
            return False, False

        midpoint = (high + low) / 2.0
        upper_candidate = midpoint - self.factor * atr
        lower_candidate = midpoint + self.factor * atr
        previous_trend = self._trend

        if (
            self._previous_close is not None
            and self._trend_up is not None
            and self._previous_close > self._trend_up
        ):
            trend_up = max(upper_candidate, self._trend_up)
        else:
            trend_up = upper_candidate

        if (
            self._previous_close is not None
            and self._trend_down is not None
            and self._previous_close < self._trend_down
        ):
            trend_down = min(lower_candidate, self._trend_down)
        else:
            trend_down = lower_candidate

        if self._trend_down is not None and close > self._trend_down:
            trend = 1
        elif self._trend_up is not None and close < self._trend_up:
            trend = -1
        else:
            trend = previous_trend

        self._previous_close = close
        self._trend_up = trend_up
        self._trend_down = trend_down
        self._trend = trend
        return trend == 1 and previous_trend == -1, trend == -1 and previous_trend == 1

    def reset(self) -> None:
        self._atr.reset()
        self._previous_close = None
        self._trend_up = None
        self._trend_down = None
        self._trend = 0


class DualDirectionTrendTrackingRenkoConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    factor: PositiveFloat = 1.0
    period: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00077


class DualDirectionTrendTrackingRenko(Strategy):
    """Reverse a managed-size position when the source trend changes direction.

    Opening orders go only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot (replacing the source fixed ``trade_size``). A
    reversal closes the open position reduce-only first; the new side is deferred to
    ``on_position_closed`` and opens only once flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, flat/pending-guarded
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualDirectionTrendTrackingRenkoConfig) -> None:
        super().__init__(config)
        if config.factor > 1000.0:
            raise ValueError("factor must be <= 1000")
        if config.period > 1000:
            raise ValueError("period must be <= 1000")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SupertrendReversalSignal(config.factor, config.period)
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price: float = 0.0
        self._stopping = False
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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update_signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if self._has_pending_orders():
            return
        close = bar.close.as_double()
        if long_signal:
            self._set_position(OrderSide.BUY, close)
        elif short_signal:
            self._set_position(OrderSide.SELL, close)

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Convert a Nautilus bar into the helper's long and short signal tuple."""
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _set_position(self, side: OrderSide, price: float) -> None:
        """Close an opposite position before submitting the reversal entry."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._pending_entry_side = side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Submit a deferred reversal only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._pending_entry_side = None
        self._stopping = False
        self._exit_pending = False
